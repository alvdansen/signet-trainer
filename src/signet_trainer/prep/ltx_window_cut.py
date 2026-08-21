"""Container-side executor for the LTX per-source plan: glob, count, cut, copy, stage.

Import tier: HEAVY-on-call — ``av`` (PyAV, present in the LTX images; upstream's own
``read_video`` uses it) is imported function-locally, so this module imports clean anywhere and
tests drive the pure parts with a monkeypatched frame counter.

The staging layout, downstream of ``notes/LTX_PREPROCESS_CONTRACT.md``'s relative-path law
(media paths resolve relative to the METADATA FILE'S PARENT, must be relative, must not escape):

    <cache_root>/.windows/                  <- the derived corpus dir
        metadata.jsonl                      <- rows {caption, media_path}, media relative to HERE
        <rel>/<stem>_{start:05d}-{length:03d}.mkv   (cut windows, FFV1 lossless RGB)
        <rel>/<still>.jpg|png               (image sources: copied verbatim)

The canonical ``preprocess_dataset`` is then called with ``dataset_file`` = that metadata.jsonl
and ``output_dir`` = the source's cache_root, so ``latents/ conditions/`` land beside
``.windows/`` and signet's ``PrecomputedDataset(cache_root)`` reads them unchanged.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from signet_trainer.prep.ltx_source_plan import LtxSourcePlan, Window

__all__ = [
    "LTX_IMAGE_CORPUS_SUFFIXES",
    "LTX_VIDEO_CORPUS_SUFFIXES",
    "LTX_WINDOWS_DIRNAME",
    "cut_window",
    "ltx_image_corpus",
    "ltx_video_corpus",
    "stage_ltx_source",
]

#: Video containers PyAV opens routinely; the derived clips are always ``.mkv`` (FFV1).
LTX_VIDEO_CORPUS_SUFFIXES: tuple[str, ...] = (".mp4", ".mov", ".mkv", ".webm", ".avi")

#: Upstream's image-branch whitelist VERBATIM (``process_videos.py:148,288`` — ``.webp``/``.heic``
#: are NOT in it despite the registered heif opener; such a file falls to the VIDEO branch and
#: PyAV chokes inside a DataLoader worker). signet refuses them at glob instead.
LTX_IMAGE_CORPUS_SUFFIXES: tuple[str, ...] = (".png", ".jpg", ".jpeg")

#: The derived corpus directory under a source's cache_root.
LTX_WINDOWS_DIRNAME: str = ".windows"


def _sidecar_rows(
    root: Path, media: list[Path], caption_extension: str, *, what: str
) -> list[tuple[str, str]]:
    """(rel, caption) for every media file; a missing sidecar ABORTS naming the files (the same
    refuse-the-silent-drop stance as ``qwen_image_source_rows``)."""
    rows: list[tuple[str, str]] = []
    missing: list[str] = []
    for m in media:
        rel = m.relative_to(root).as_posix()
        sidecar = m.with_suffix(caption_extension)
        if not sidecar.is_file():
            missing.append(rel)
            continue
        rows.append((rel, sidecar.read_text(encoding="utf-8").strip()))
    if missing:
        shown = ", ".join(missing[:10]) + (" …" if len(missing) > 10 else "")
        raise RuntimeError(
            f"[ltx_preprocess] {len(missing)} {what}(s) in {root} have no {caption_extension} "
            f"caption sidecar: {shown}. A declared corpus member that cannot train is an error, "
            f"not a silent drop."
        )
    return rows


def _video_frame_count(path: Path) -> int:
    """Frame count, metadata-first, mirroring upstream ``get_video_frame_count``: the stream's
    declared ``frames``, else ``duration x rate``, else a full decode count. Estimate-grade for
    VFR containers — exactly the number upstream's own min-frames filter would see."""
    import av  # noqa: PLC0415 — container tier

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.frames:
            return int(stream.frames)
        if stream.duration is not None and stream.average_rate is not None:
            return int(stream.duration * stream.time_base * stream.average_rate)
        return sum(1 for _ in container.decode(video=0))


def ltx_image_corpus(directory: str, caption_extension: str = ".txt") -> list[tuple[str, str]]:
    """Enumerate a ``kind: image`` source for LTX: ``(rel, caption)`` rows.

    A present-but-unsupported image format (``.webp`` etc.) is REFUSED, not skipped: upstream's
    image branch whitelists png/jpg/jpeg only, and anything else would fall to the video branch
    and die inside a DataLoader worker after the metered container is already billing.
    """
    root = Path(directory)
    if not root.is_dir():
        raise RuntimeError(f"[ltx_preprocess] source directory {directory!r} does not exist.")
    files = sorted(p for p in root.rglob("*") if p.is_file())
    unsupported = [
        p.relative_to(root).as_posix()
        for p in files
        if p.suffix.lower() in (".webp", ".heic", ".heif", ".bmp", ".tif", ".tiff")
    ]
    if unsupported:
        raise RuntimeError(
            f"[ltx_preprocess] unsupported image format(s) in {directory!r}: "
            f"{', '.join(unsupported[:10])}. Upstream's image branch reads ONLY "
            f"{'/'.join(LTX_IMAGE_CORPUS_SUFFIXES)} (process_videos.py:148,288); anything else "
            f"falls to the VIDEO branch and dies mid-encode. Convert or remove them."
        )
    media = [p for p in files if p.suffix.lower() in LTX_IMAGE_CORPUS_SUFFIXES]
    if not media:
        raise RuntimeError(
            f"[ltx_preprocess] source directory {directory!r} holds no corpus image "
            f"({'/'.join(LTX_IMAGE_CORPUS_SUFFIXES)})."
        )
    return _sidecar_rows(root, media, caption_extension, what="corpus image")


def ltx_video_corpus(
    directory: str, caption_extension: str = ".txt"
) -> list[tuple[str, int, str]]:
    """Enumerate a ``kind: video`` source for LTX: ``(rel, frame_count, caption)`` rows."""
    root = Path(directory)
    if not root.is_dir():
        raise RuntimeError(f"[ltx_preprocess] source directory {directory!r} does not exist.")
    media = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in LTX_VIDEO_CORPUS_SUFFIXES
    )
    if not media:
        raise RuntimeError(
            f"[ltx_preprocess] source directory {directory!r} holds no corpus video "
            f"({'/'.join(LTX_VIDEO_CORPUS_SUFFIXES)})."
        )
    rows = _sidecar_rows(root, media, caption_extension, what="corpus video")
    return [
        (rel, _video_frame_count(root / rel), caption) for rel, caption in rows
    ]


def cut_window(src: Path, dst: Path, window: Window) -> None:
    """Cut ``[start, start + length)`` of ``src`` into ``dst`` as FFV1/Matroska, frame-exact.

    Decode-and-slice (never keyframe-seek stream copy — frame-INEXACT on open-GOP sources), then
    LOSSLESS RGB encode: the pixels the canonical encoder will decode from ``dst`` are exactly
    the pixels signet decoded from ``src``. A window running past the end of the clip ABORTS —
    the plan was built from a frame COUNT estimate, and training a short window silently would be
    the padded-tail defect ``_h3_read_video_rgb`` refuses for the same reason.
    """
    import av  # noqa: PLC0415 — container tier

    end = window.start + window.length
    taken = 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(src)) as in_container:
        in_stream = in_container.streams.video[0]
        rate = in_stream.average_rate or 24
        with av.open(str(dst), mode="w") as out_container:
            out_stream = None
            for index, frame in enumerate(in_container.decode(video=0)):
                if index < window.start:
                    continue
                if index >= end:
                    break
                if out_stream is None:
                    out_stream = out_container.add_stream("ffv1", rate=rate)
                    out_stream.width = frame.width
                    out_stream.height = frame.height
                    out_stream.pix_fmt = "bgr0"  # FFV1 lossless RGB layout
                rgb = frame.reformat(format="bgr0")
                for packet in out_stream.encode(rgb):
                    out_container.mux(packet)
                taken += 1
            if out_stream is not None:
                for packet in out_stream.encode():
                    out_container.mux(packet)
    if taken != window.length:
        dst.unlink(missing_ok=True)
        raise RuntimeError(
            f"[ltx_preprocess] window {window.start}+{window.length} of {src} decoded to only "
            f"{taken} frame(s) — the corpus frame count was an over-estimate (VFR/edit-list "
            f"container). Refusing the short window rather than training a clip the plan never "
            f"priced."
        )


def stage_ltx_source(
    *, directory: str, cache_root: str, plan: LtxSourcePlan, overwrite: bool = False
) -> str:
    """Materialize a source's derived corpus under ``<cache_root>/.windows/``; return the derived
    ``metadata.jsonl`` path. Existing derived clips are SKIPPED unless ``overwrite`` (the same
    resume semantics as the canonical encoder's own ``overwrite``)."""
    src_root = Path(directory)
    windows_root = Path(cache_root) / LTX_WINDOWS_DIRNAME
    windows_root.mkdir(parents=True, exist_ok=True)
    for item in plan.items:
        dst = windows_root / item.out_rel
        if dst.exists() and not overwrite:
            continue
        if item.window is None:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_root / item.src_rel, dst)
        else:
            cut_window(src_root / item.src_rel, dst, item.window)
    metadata_path = windows_root / "metadata.jsonl"
    with metadata_path.open("w", encoding="utf-8") as fh:
        for row in plan.metadata_rows():
            fh.write(json.dumps(row) + "\n")
    return str(metadata_path)
