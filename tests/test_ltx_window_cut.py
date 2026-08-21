"""``prep/ltx_window_cut.py`` — the staging executor, tested av-free.

``av`` lives only inside ``cut_window``/``_video_frame_count`` (container tier); these tests
monkeypatch the frame counter and the cutter, so what is under test is the CONTRACT: glob
discipline (sidecars, upstream's image whitelist), the derived-corpus layout, resume semantics,
and the metadata the canonical encoder will read.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from signet_trainer.prep import ltx_window_cut as cut_mod
from signet_trainer.prep.ltx_source_plan import (
    plan_ltx_image_source,
    plan_ltx_video_source,
)
from signet_trainer.prep.ltx_window_cut import (
    ltx_image_corpus,
    ltx_video_corpus,
    stage_ltx_source,
)


def _corpus(tmp_path: Path) -> Path:
    root = tmp_path / "videos"
    (root / "sub").mkdir(parents=True)
    (root / "a.mp4").write_bytes(b"x")
    (root / "a.txt").write_text("a runs", encoding="utf-8")
    (root / "sub" / "b.mov").write_bytes(b"x")
    (root / "sub" / "b.txt").write_text("b waves", encoding="utf-8")
    return root


def test_video_corpus_globs_counts_and_captions(monkeypatch, tmp_path):
    root = _corpus(tmp_path)
    monkeypatch.setattr(cut_mod, "_video_frame_count", lambda p: 81)
    rows = ltx_video_corpus(str(root))
    assert rows == [("a.mp4", 81, "a runs"), ("sub/b.mov", 81, "b waves")]


def test_video_corpus_refuses_a_missing_sidecar_naming_it(monkeypatch, tmp_path):
    root = _corpus(tmp_path)
    (root / "c.mp4").write_bytes(b"x")  # no sidecar
    monkeypatch.setattr(cut_mod, "_video_frame_count", lambda p: 81)
    with pytest.raises(RuntimeError, match="c.mp4"):
        ltx_video_corpus(str(root))


def test_image_corpus_refuses_upstreams_unsupported_formats(tmp_path):
    """A .webp present in the corpus dies at glob with the upstream branch named — upstream
    whitelists png/jpg/jpeg only and a .webp falls to the VIDEO branch mid-encode."""
    root = tmp_path / "imgs"
    root.mkdir()
    (root / "ok.jpg").write_bytes(b"x")
    (root / "ok.txt").write_text("fine", encoding="utf-8")
    (root / "bad.webp").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="bad.webp"):
        ltx_image_corpus(str(root))


def test_stage_cuts_windows_copies_stills_and_writes_the_derived_metadata(monkeypatch, tmp_path):
    root = _corpus(tmp_path)
    cache_root = tmp_path / "cache_motion"
    cut_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        cut_mod,
        "cut_window",
        lambda src, dst, window: (
            dst.parent.mkdir(parents=True, exist_ok=True),
            dst.write_bytes(b"clip"),
            cut_calls.append((src.name, dst.name)),
        ),
    )
    plan = plan_ltx_video_source(
        source_id="motion",
        resolution=(640, 352),
        extraction="head",
        target_frames=(1, 49),
        clips=[("a.mp4", 81, "a runs"), ("sub/b.mov", 81, "b waves")],
    )
    metadata_path = stage_ltx_source(
        directory=str(root), cache_root=str(cache_root), plan=plan
    )
    windows_root = cache_root / ".windows"
    assert Path(metadata_path) == windows_root / "metadata.jsonl"
    rows = [json.loads(line) for line in Path(metadata_path).read_text().splitlines()]
    # media paths are relative to the metadata file's PARENT — the upstream relative-path law
    assert rows[0] == {"caption": "a runs", "media_path": "a_00000-001.mkv"}
    assert (windows_root / "sub" / "b_00000-049.mkv").is_file()
    assert len(cut_calls) == 4  # 2 clips x 2 satisfiable targets

    # RESUME: a second stage with the clips already present cuts NOTHING new
    cut_calls.clear()
    stage_ltx_source(directory=str(root), cache_root=str(cache_root), plan=plan)
    assert cut_calls == [], "existing derived clips are skipped unless overwrite"


def test_stage_copies_image_sources_verbatim(tmp_path):
    root = tmp_path / "imgs"
    (root / "d").mkdir(parents=True)
    (root / "d" / "s.png").write_bytes(b"png-bytes")
    plan = plan_ltx_image_source(
        source_id="stills", resolution=(1024, 576), images=[("d/s.png", "a still")]
    )
    cache_root = tmp_path / "cache_stills"
    metadata_path = stage_ltx_source(
        directory=str(root), cache_root=str(cache_root), plan=plan
    )
    staged = cache_root / ".windows" / "d" / "s.png"
    assert staged.read_bytes() == b"png-bytes"
    row = json.loads(Path(metadata_path).read_text().splitlines()[0])
    assert row == {"caption": "a still", "media_path": "d/s.png"}
