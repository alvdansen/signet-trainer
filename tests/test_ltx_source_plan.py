"""``prep/ltx_source_plan.py`` — the pre-trim plan that carries musubi extraction onto LTX.

The design constraints under test come from the upstream contract transcription
(``notes/LTX_PREPROCESS_CONTRACT.md``): no per-row frame range upstream (windows must be
distinct files), path-derived naming with silent duplicate collapse (collisions REFUSED here),
frames-first ``(F, H, W)`` buckets built from EMITTED lengths so every derived clip matches its
bucket exactly.
"""

from __future__ import annotations

import pytest

from signet_trainer.prep.extraction import Window, enumerate_buckets, round_target_frames
from signet_trainer.prep.ltx_source_plan import (
    LTX_FRAME_LAW_STRIDE,
    LTX_RESOLUTION_STEP,
    plan_ltx_image_source,
    plan_ltx_video_source,
)

# ------------------------------------------------------------------ parameterized laws (W2 engine)


def test_the_ltx_resolution_step_enumerates_x32_buckets():
    buckets = enumerate_buckets(960, 544, step=LTX_RESOLUTION_STEP)
    assert buckets, "the budget is large enough to enumerate"
    for w, h in buckets:
        assert w % 32 == 0 and h % 32 == 0, f"bucket {w}x{h} violates LTX's %32 law"


def test_the_ltx_frame_stride_rounds_to_8k_plus_1():
    assert round_target_frames([49], stride=LTX_FRAME_LAW_STRIDE) == (49,)
    assert round_target_frames([45], stride=LTX_FRAME_LAW_STRIDE) == (41,)
    assert round_target_frames([1], stride=LTX_FRAME_LAW_STRIDE) == (1,)


# ------------------------------------------------------------------ video planning


def test_head_windows_become_distinct_files_with_exact_buckets():
    plan = plan_ltx_video_source(
        source_id="motion",
        resolution=(640, 352),
        extraction="head",
        target_frames=(1, 25),
        clips=[("clips/a.mp4", 81, "a runs"), ("clips/b.mp4", 20, "b waves")],
    )
    # a satisfies both targets; b only the 1-frame target — buckets from EMITTED lengths,
    # frames FIRST, (F, H, W) with H=352, W=640 (the config declares (W, H)).
    assert plan.buckets == ((1, 352, 640), (25, 352, 640))
    assert [(i.src_rel, i.window, i.out_rel) for i in plan.items] == [
        ("clips/a.mp4", Window(0, 1), "clips/a_00000-001.mkv"),
        ("clips/a.mp4", Window(0, 25), "clips/a_00000-025.mkv"),
        ("clips/b.mp4", Window(0, 1), "clips/b_00000-001.mkv"),
    ]


def test_uniform_windows_carry_their_start_in_the_derived_name():
    plan = plan_ltx_video_source(
        source_id="motion",
        resolution=(640, 352),
        extraction="uniform",
        target_frames=(41,),
        clips=[("c.mp4", 81, "c spins")],
        frame_sample=2,
    )
    assert [i.out_rel for i in plan.items] == ["c_00000-041.mkv", "c_00040-041.mkv"]
    assert plan.metadata_rows() == [
        {"caption": "c spins", "media_path": "c_00000-041.mkv"},
        {"caption": "c spins", "media_path": "c_00040-041.mkv"},
    ]


def test_a_source_yielding_zero_windows_is_refused_not_silently_empty():
    with pytest.raises(ValueError, match="ZERO windows"):
        plan_ltx_video_source(
            source_id="motion",
            resolution=(640, 352),
            extraction="head",
            target_frames=(49,),
            clips=[("short.mp4", 20, "too short")],
        )


def test_a_derived_name_collision_is_refused_naming_both_sources():
    """clip.mp4 and clip.mov produce the same derived stem — upstream would silently overwrite
    (the contract's duplicate-media collapse); the planner refuses instead."""
    with pytest.raises(ValueError, match="clip.mov"):
        plan_ltx_video_source(
            source_id="motion",
            resolution=(640, 352),
            extraction="head",
            target_frames=(9,),
            clips=[("clip.mp4", 81, "x"), ("clip.mov", 81, "y")],
        )


# ------------------------------------------------------------------ image planning


def test_image_sources_copy_verbatim_under_one_f1_bucket():
    plan = plan_ltx_image_source(
        source_id="stills",
        resolution=(1024, 576),
        images=[("s1.jpg", "portrait"), ("dir/s2.png", "wide")],
    )
    assert plan.buckets == ((1, 576, 1024),)
    assert all(i.window is None for i in plan.items)
    assert [i.out_rel for i in plan.items] == ["s1.jpg", "dir/s2.png"]
    assert plan.metadata_rows()[1] == {"caption": "wide", "media_path": "dir/s2.png"}


def test_an_empty_image_source_is_refused():
    with pytest.raises(ValueError, match="no corpus images"):
        plan_ltx_image_source(source_id="stills", resolution=(1024, 576), images=[])
