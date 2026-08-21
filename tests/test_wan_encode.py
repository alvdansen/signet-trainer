"""``prep/wan_encode.py`` — the native wan per-source encode, tested with the GPU pieces mocked.

Under test: the ITEM PLAN (windows via the transcribed engine, head's decode cap, zero-window
refusal), the cache LAYOUT (per-window latents/conditions pairs — signet's 1:1 pairing law, text
encoded ONCE per clip), resume semantics, naming, and the VAE-stats parity self-check.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from signet_trainer.prep import wan_encode as we  # noqa: E402
from signet_trainer.prep.extraction import Window  # noqa: E402
from signet_trainer.prep.wan_encode import (  # noqa: E402
    WAN_LATENTS_MEAN,
    WAN_LATENTS_STD,
    assert_wan_vae_stats,
    encode_wan_source,
    wan_out_rel,
)


def test_out_rel_carries_the_window_identity_and_stills_stay_bare():
    assert wan_out_rel("clips/a.mp4", Window(36, 45)) == "clips/a_00036-045.pt"
    assert wan_out_rel("stills/s.jpg", None) == "stills/s.pt"


def test_vae_stats_parity_check_accepts_the_transcription_and_refuses_a_stranger():
    good = SimpleNamespace(
        config=SimpleNamespace(latents_mean=list(WAN_LATENTS_MEAN), latents_std=list(WAN_LATENTS_STD))
    )
    assert_wan_vae_stats(good)
    bad = SimpleNamespace(
        config=SimpleNamespace(latents_mean=[0.0] * 16, latents_std=list(WAN_LATENTS_STD))
    )
    with pytest.raises(RuntimeError, match="latents_mean"):
        assert_wan_vae_stats(bad)


def _video_corpus(tmp_path: Path) -> Path:
    root = tmp_path / "videos"
    root.mkdir()
    for name, caption in (("a.mp4", "a runs"), ("b.mp4", "b waves")):
        (root / name).write_bytes(b"x")
        (root / name).with_suffix(".txt").write_text(caption, encoding="utf-8")
    return root


def _mock_heavies(monkeypatch, *, text_calls: list[str]) -> None:
    # _video_frame_count is imported FUNCTION-LOCALLY from ltx_window_cut, so the patch target
    # is that module's attribute (read at call time).
    monkeypatch.setattr(
        "signet_trainer.prep.ltx_window_cut._video_frame_count", lambda p: 81
    )
    monkeypatch.setattr(
        we,
        "_decode_window_frames",
        lambda path, window: [torch.zeros(8, 6, 3).numpy().astype("uint8")] * window.length,
    )
    monkeypatch.setattr(we, "_encode_pixels", lambda vae, pixels: torch.zeros(16, 1, 1, 1))
    monkeypatch.setattr(
        we,
        "_encode_caption",
        lambda te, tok, caption: (text_calls.append(caption), torch.zeros(5, 4096))[1],
    )


def _source(root: Path, cache: Path, **overrides) -> dict:
    base = {
        "id": "motion",
        "kind": "video",
        "directory": str(root),
        "cache_root": str(cache),
        "caption_extension": ".txt",
        "width": 640,
        "height": 352,
        "extraction": "uniform",
        "target_frames": [45],
        "frame_stride": 1,
        "frame_sample": 2,
        "max_frames": 129,
    }
    base.update(overrides)
    return base


def test_windows_become_paired_payloads_and_text_encodes_once_per_clip(monkeypatch, tmp_path):
    root = _video_corpus(tmp_path)
    cache = tmp_path / "cache"
    text_calls: list[str] = []
    _mock_heavies(monkeypatch, text_calls=text_calls)
    census = encode_wan_source(
        source=_source(root, cache), vae=None, text_encoder=None, tokenizer=None
    )
    # 2 clips x uniform K=2 over [45] on 81 frames -> windows (0,45) + (36,45) each
    assert census == {"items": 4, "encoded": 4, "skipped": 0}
    for rel in ("a_00000-045.pt", "a_00036-045.pt", "b_00000-045.pt", "b_00036-045.pt"):
        assert (cache / "latents" / rel).is_file(), rel
        payload = torch.load(cache / "conditions" / rel, weights_only=True)
        assert payload["t5_embeds"].shape == (5, 4096)
    assert sorted(text_calls) == ["a runs", "b waves"], (
        "text encodes ONCE per clip, shared by its windows — the musubi TE-cache law"
    )

    # RESUME: a second run encodes nothing new
    text_calls.clear()
    census2 = encode_wan_source(
        source=_source(root, cache), vae=None, text_encoder=None, tokenizer=None
    )
    assert census2 == {"items": 4, "encoded": 0, "skipped": 4}
    assert text_calls == []


def test_head_mode_caps_the_planning_count_at_the_largest_target(monkeypatch, tmp_path):
    """head ALONE truncates the decode (musubi image_video_dataset.py:669-671): the plan count
    for an 81-frame clip under head [1, 21] is 21, so windows are (0,1) and (0,21) — and a
    hypothetical 45-frame target absent from the list can never leak in via full decode."""
    root = _video_corpus(tmp_path)
    cache = tmp_path / "cache"
    text_calls: list[str] = []
    _mock_heavies(monkeypatch, text_calls=text_calls)
    census = encode_wan_source(
        source=_source(
            root, cache, extraction="head", target_frames=[1, 21], frame_sample=1
        ),
        vae=None,
        text_encoder=None,
        tokenizer=None,
    )
    assert census["items"] == 4  # 2 clips x 2 targets
    assert (cache / "latents" / "a_00000-001.pt").is_file()
    assert (cache / "latents" / "a_00000-021.pt").is_file()


def test_zero_windows_is_refused_not_silently_empty(monkeypatch, tmp_path):
    root = _video_corpus(tmp_path)
    text_calls: list[str] = []
    _mock_heavies(monkeypatch, text_calls=text_calls)
    monkeypatch.setattr(
        "signet_trainer.prep.ltx_window_cut._video_frame_count", lambda p: 20
    )  # shorter than every target
    with pytest.raises(RuntimeError, match="ZERO windows"):
        encode_wan_source(
            source=_source(root, tmp_path / "cache"),
            vae=None,
            text_encoder=None,
            tokenizer=None,
        )


def test_image_sources_encode_single_frames(monkeypatch, tmp_path):
    root = tmp_path / "imgs"
    root.mkdir()
    import numpy as np
    from PIL import Image

    Image.fromarray(np.zeros((64, 48, 3), dtype=np.uint8)).save(root / "s.png")
    (root / "s.txt").write_text("a still", encoding="utf-8")
    cache = tmp_path / "cache"
    text_calls: list[str] = []
    _mock_heavies(monkeypatch, text_calls=text_calls)
    census = encode_wan_source(
        source=_source(root, cache, kind="image", extraction="image", target_frames=[]),
        vae=None,
        text_encoder=None,
        tokenizer=None,
    )
    assert census == {"items": 1, "encoded": 1, "skipped": 0}
    assert (cache / "latents" / "s.pt").is_file()
