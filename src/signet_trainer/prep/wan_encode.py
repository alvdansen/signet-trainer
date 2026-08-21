"""Native wan per-source pre-encode — musubi bucketing + windows, signet cache layout.

The FIRST full consumer of ``prep/extraction.py`` on a signet-owned encode pass: per source,
clips are bucketed by the musubi laws (area-capped x16 buckets, nearest-linear-aspect
assignment, cover+center-crop), windows are drawn by the transcribed mode table, pixels are
VAE-encoded with the Wan 2.1 per-channel normalization, and umT5 text rides varlen — everything
``notes/WAN_NATIVE_SPEC.md`` transcribed, emitted into the SIGNET layout
(``latents/`` + ``conditions/`` ``.pt`` pairs under the source's cache_root) that
``PrecomputedDataset`` + ``WanStrategy`` read unchanged.

PAIRING LAW: signet's ``PrecomputedDataset`` pairs sources 1:1 by relative path, so every WINDOW
gets its own ``conditions/`` payload (the clip's umT5 states, encoded ONCE per clip and written
per window — musubi shares one TE cache file per clip through its own loader; signet duplicates
the small [L, 4096] payload instead of teaching the loader a sharing rule).

PARITY SELF-CHECK: the VAE's own ``latents_mean``/``latents_std`` config is asserted against the
16-channel constants transcribed from musubi's ``vae.py:663-698`` before any encode — a diffusers
snapshot with different stats would train latents the oracle never saw, at an ordinary loss.

Import tier: HEAVY-on-call — torch/av/PIL imports live inside functions; the module imports
clean anywhere.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from signet_trainer.prep.extraction import (
    Window,
    assign_bucket,
    cover_center_crop,
    enumerate_buckets,
    extract_windows,
    head_decode_limit,
    window_item_suffix,
)

__all__ = [
    "WAN_LATENTS_MEAN",
    "WAN_LATENTS_STD",
    "assert_wan_vae_stats",
    "encode_wan_source",
    "wan_out_rel",
]

#: The Wan 2.1 16-channel latent normalization — transcribed from musubi ``vae.py:663-698``
#: (``self.scale = [mean, 1.0/std]``). The cache stores ``(mu - mean) / std``; train applies NO
#: further scaling (``scale_shift_latents`` is identity upstream).
WAN_LATENTS_MEAN: tuple[float, ...] = (
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
)
WAN_LATENTS_STD: tuple[float, ...] = (
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
)


def assert_wan_vae_stats(vae: Any) -> None:
    """The parity self-check: the loaded VAE's declared stats must equal the transcription."""
    mean = [round(float(v), 4) for v in vae.config.latents_mean]
    std = [round(float(v), 4) for v in vae.config.latents_std]
    if mean != [round(v, 4) for v in WAN_LATENTS_MEAN] or std != [
        round(v, 4) for v in WAN_LATENTS_STD
    ]:
        raise RuntimeError(
            "[wan_encode] the loaded VAE's latents_mean/std differ from the Wan 2.1 constants "
            "this port transcribed (musubi vae.py:663-698) — a different snapshot would train "
            "latents the oracle never saw. Refusing before any encode."
        )


def wan_out_rel(src_rel: str, window: Window | None) -> str:
    """The cache-relative payload path for one item: ``{rel}_{start:05d}-{length:03d}.pt`` for a
    window, ``{rel}.pt`` for a still — the musubi item identity, signet suffix."""
    rel = Path(src_rel)
    if window is None:
        return str(rel.with_suffix(".pt")).replace("\\", "/")
    return str(
        rel.with_name(f"{rel.stem}_{window_item_suffix(window)}.pt")
    ).replace("\\", "/")


def _decode_window_frames(path: Path, window: Window) -> list[Any]:
    """Frame-exact decode of ``[start, start + length)`` as RGB numpy arrays; refuses short."""
    import av  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    end = window.start + window.length
    frames: list[Any] = []
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index < window.start:
                continue
            if index >= end:
                break
            frames.append(np.asarray(frame.to_rgb().to_ndarray(), dtype=np.uint8))
    if len(frames) != window.length:
        raise RuntimeError(
            f"[wan_encode] window {window.start}+{window.length} of {path} decoded to only "
            f"{len(frames)} frame(s) — the plan's frame count over-estimated (VFR container). "
            f"Refusing the short window rather than encoding a clip the plan never priced."
        )
    return frames


def _fit_frames(frames: Sequence[Any], bucket_w: int, bucket_h: int) -> Any:
    """cover + center-crop each frame to the bucket -> float tensor [C, F, H, W] in [-1, 1]
    (musubi: pixels / 127.5 - 1, ``wan_cache_latents.py:35``)."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    first = frames[0]
    src_h, src_w = first.shape[0], first.shape[1]
    (resize_w, resize_h), crop_box = cover_center_crop(src_w, src_h, bucket_w, bucket_h)
    fitted: list[Any] = []
    for arr in frames:
        image = Image.fromarray(arr).convert("RGB")
        if image.size != (resize_w, resize_h):
            image = image.resize((resize_w, resize_h), Image.Resampling.LANCZOS)
        image = image.crop(crop_box)
        fitted.append(np.array(image, dtype=np.uint8))
    stacked = torch.from_numpy(np.stack(fitted, axis=0))  # [F, H, W, C]
    pixels = stacked.permute(3, 0, 1, 2).contiguous().float() / 127.5 - 1.0  # [C, F, H, W]
    return pixels


def _encode_pixels(vae: Any, pixels: Any) -> Any:
    """[C, F, H, W] in [-1, 1] -> normalized latents [16, F_lat, H_lat, W_lat] (mu only —
    deterministic, musubi ``vae.py:562-568``), on CPU for the cache write."""
    import torch  # noqa: PLC0415

    device = next(vae.parameters()).device
    dtype = next(vae.parameters()).dtype
    with torch.no_grad():
        posterior = vae.encode(pixels.unsqueeze(0).to(device=device, dtype=dtype)).latent_dist
        mu = posterior.mode()[0].float()  # [16, F_lat, H_lat, W_lat]
    mean = torch.tensor(WAN_LATENTS_MEAN).view(-1, 1, 1, 1)
    std = torch.tensor(WAN_LATENTS_STD).view(-1, 1, 1, 1)
    return ((mu.cpu() - mean) / std).to(torch.bfloat16)


def _encode_caption(text_encoder: Any, tokenizer: Any, caption: str) -> Any:
    """umT5 varlen states: tokenize at max 512, run the encoder, TRUNCATE to the mask length —
    the unpadded ``[L, 4096]`` payload (musubi ``t5.py:510-514``)."""
    import torch  # noqa: PLC0415

    device = next(text_encoder.parameters()).device
    tokenized = tokenizer(
        caption, padding="max_length", truncation=True, max_length=512, return_tensors="pt"
    )
    with torch.no_grad():
        states = text_encoder(
            tokenized.input_ids.to(device), attention_mask=tokenized.attention_mask.to(device)
        ).last_hidden_state[0]
    length = int(tokenized.attention_mask.sum())
    return states[:length].cpu().to(torch.bfloat16)


def encode_wan_source(
    *,
    source: dict[str, Any],
    vae: Any,
    text_encoder: Any,
    tokenizer: Any,
    overwrite: bool = False,
) -> dict[str, int]:
    """Encode ONE source end-to-end into its cache_root; returns the census row.

    ``source`` carries the entrypoint plan unit: id/kind/directory/cache_root/caption_extension/
    width/height/extraction/target_frames/frame_stride/frame_sample/max_frames — target_frames
    already law-checked by SourceSpec (N*4+1) at config load.
    """
    import json  # noqa: PLC0415
    import torch  # noqa: PLC0415

    from signet_trainer.prep.ltx_window_cut import (  # noqa: PLC0415 — shared glob discipline
        _sidecar_rows,
        _video_frame_count,
        LTX_VIDEO_CORPUS_SUFFIXES,
    )
    from signet_trainer.prep.qwen_image_encode import (  # noqa: PLC0415
        QWEN_IMAGE_CORPUS_SUFFIXES,
    )

    root = Path(str(source["directory"]))
    if not root.is_dir():
        raise RuntimeError(f"[wan_encode] source directory {root} does not exist on the Volume.")
    cache_root = Path(str(source["cache_root"]))
    latents_dir = cache_root / "latents"
    conditions_dir = cache_root / "conditions"
    caption_extension = str(source["caption_extension"])
    buckets = enumerate_buckets(int(source["width"]), int(source["height"]))
    target_frames = tuple(int(f) for f in source.get("target_frames", ()))

    items: list[tuple[str, Window | None, str]] = []  # (src_rel, window, caption)
    if source["kind"] == "image":
        media = sorted(
            p for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in QWEN_IMAGE_CORPUS_SUFFIXES
        )
        if not media:
            raise RuntimeError(f"[wan_encode] source {source['id']!r}: no corpus image in {root}.")
        for rel, caption in _sidecar_rows(root, media, caption_extension, what="corpus image"):
            items.append((rel, None, caption))
    else:
        media = sorted(
            p for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in LTX_VIDEO_CORPUS_SUFFIXES
        )
        if not media:
            raise RuntimeError(f"[wan_encode] source {source['id']!r}: no corpus video in {root}.")
        mode = str(source["extraction"])
        decode_cap = head_decode_limit(target_frames) if mode == "head" else None
        for rel, caption in _sidecar_rows(root, media, caption_extension, what="corpus video"):
            frame_count = _video_frame_count(root / rel)
            plan_count = min(frame_count, decode_cap) if decode_cap else frame_count
            for window in extract_windows(
                mode,
                plan_count,
                target_frames,
                frame_stride=int(source.get("frame_stride", 1)),
                frame_sample=int(source.get("frame_sample", 1)),
                max_frames=int(source.get("max_frames", 129)),
            ):
                items.append((rel, window, caption))
        if not items:
            raise RuntimeError(
                f"[wan_encode] source {source['id']!r}: extraction {mode!r} over target_frames "
                f"{list(target_frames)} yields ZERO windows — every clip is shorter than every "
                f"target. An empty source contributes nothing at an ordinary loss."
            )

    encoded = 0
    skipped = 0
    text_cache: dict[str, Any] = {}
    for src_rel, window, caption in items:
        out_rel = wan_out_rel(src_rel, window)
        latent_path = latents_dir / out_rel
        condition_path = conditions_dir / out_rel
        if latent_path.is_file() and condition_path.is_file() and not overwrite:
            skipped += 1
            continue
        if window is None:
            import numpy as np  # noqa: PLC0415
            from PIL import Image  # noqa: PLC0415

            arr = np.array(Image.open(root / src_rel).convert("RGB"), dtype=np.uint8)
            frames = [arr]
        else:
            frames = _decode_window_frames(root / src_rel, window)
        first = frames[0]
        bucket_w, bucket_h = assign_bucket(first.shape[1], first.shape[0], buckets)
        pixels = _fit_frames(frames, bucket_w, bucket_h)
        latents = _encode_pixels(vae, pixels)
        if src_rel not in text_cache:
            text_cache[src_rel] = _encode_caption(text_encoder, tokenizer, caption)
        latent_path.parent.mkdir(parents=True, exist_ok=True)
        condition_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"latents": latents}, latent_path)
        torch.save({"t5_embeds": text_cache[src_rel], "caption": caption}, condition_path)
        encoded += 1

    census = {"items": len(items), "encoded": encoded, "skipped": skipped}
    (cache_root / "WAN_ENCODE_CENSUS.json").write_text(
        json.dumps({"source": source["id"], **census}), encoding="utf-8"
    )
    return census
