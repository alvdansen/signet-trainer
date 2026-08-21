"""prep.extraction — the musubi bucketing/window arithmetic, pinned against the transcription.

Every named trap from the musubi @8934cfb transcription is a case here: the round-then-dedup
collapse, head's decode truncation, uniform's silent rewrite at K=1 and its duplicate windows on
short clips, chunk's every-frame explosion at target 1, floor-capped both-orientation buckets,
linear-AR area-blind assignment, cover+center-crop.
"""

from __future__ import annotations

import pytest

from signet_trainer.prep.extraction import (
    Window,
    assign_bucket,
    cover_center_crop,
    enumerate_buckets,
    extract_windows,
    head_decode_limit,
    round_target_frames,
    window_item_suffix,
)

# ------------------------------------------------------------------------ buckets


def test_buckets_are_floor16_area_capped_with_both_orientations():
    area = 960 * 544
    buckets = enumerate_buckets(960, 544)
    for w, h in buckets:
        assert w % 16 == 0 and h % 16 == 0
        assert w * h <= area, f"bucket {w}x{h} exceeds the area budget"
    # both orientations generated
    assert all((h, w) in buckets for w, h in buckets)
    # the enumeration spans from the halved sqrt floor upward (musubi bucket.py:93-102)
    assert min(w for w, _ in buckets) == 352


def test_assignment_is_nearest_linear_aspect_ratio_and_area_blind():
    buckets = enumerate_buckets(960, 544)
    big = assign_bucket(4000, 3000, buckets)
    tiny = assign_bucket(40, 30, buckets)
    assert big == tiny  # area-blind: same 4:3 aspect -> same bucket
    portrait = assign_bucket(1080, 1920, buckets)
    assert portrait[0] < portrait[1]  # a portrait source lands in a portrait bucket


def test_cover_center_crop_covers_then_crops_never_pads():
    (rw, rh), (left, top, right, bottom) = cover_center_crop(1920, 1080, 832, 480)
    assert rw >= 832 and rh >= 480  # COVER: both dims at least the bucket
    assert (right - left, bottom - top) == (832, 480)
    assert left >= 0 and top >= 0  # crop stays inside the resized frame


# ------------------------------------------------------------------- the frame law


def test_target_frames_round_floor_to_n4_plus_1():
    assert round_target_frames([25]) == (25,)
    assert round_target_frames([26]) == (25,)
    assert round_target_frames([24]) == (21,)
    assert round_target_frames([1]) == (1,)


def test_the_round_then_dedup_collapse_is_reproduced_not_fixed():
    """THE transcription trap: [24, 25] -> [21, 25]; [25, 26, 27, 28] -> [25]. Item counts change
    silently upstream — this port returns the collapsed tuple exactly and the census is where a
    collapse becomes visible."""
    assert round_target_frames([24, 25]) == (21, 25)
    assert round_target_frames([25, 26, 27, 28]) == (25,)


def test_sub_one_targets_are_refused_here_though_upstream_would_garbage():
    with pytest.raises(ValueError, match="below 1"):
        round_target_frames([0])


def test_head_decode_limit_is_max_target():
    assert head_decode_limit((1, 25)) == 25


# ------------------------------------------------------------------- window table


def test_head_yields_one_window_per_satisfiable_target():
    t = round_target_frames([1, 25])
    assert extract_windows("head", 30, t) == (Window(0, 1), Window(0, 25))
    # N < 25: only the 1-frame window remains; frame_sample is IGNORED by head
    assert extract_windows("head", 20, t, frame_sample=2) == (Window(0, 1),)


def test_chunk_tiles_non_overlapping_and_target_1_explodes():
    assert extract_windows("chunk", 50, (21,)) == (Window(0, 21), Window(21, 21))
    every_frame = extract_windows("chunk", 10, (1,))
    assert len(every_frame) == 10  # the documented explosion: every frame becomes an item


def test_slide_steps_by_stride_only():
    ws = extract_windows("slide", 30, (21,), frame_stride=4)
    assert ws == (Window(0, 21), Window(4, 21), Window(8, 21))


def test_uniform_spreads_k_starts_and_k1_silently_becomes_head():
    ws = extract_windows("uniform", 45, (21,), frame_sample=3)
    assert ws == (Window(0, 21), Window(12, 21), Window(24, 21))
    # K == 1 -> the silent upstream rewrite to head, reproduced deliberately
    assert extract_windows("uniform", 45, (21,), frame_sample=1) == (Window(0, 21),)


def test_uniform_duplicate_starts_collapse_on_short_clips():
    """Upstream keeps duplicate linspace starts (identical cache paths encode twice, land once);
    this port collapses them explicitly — the same on-disk outcome, visible."""
    ws = extract_windows("uniform", 22, (21,), frame_sample=4)  # span 1 -> only starts 0 and 1
    assert ws == (Window(0, 21), Window(1, 21))


def test_full_applies_the_frame_law_directly_and_caps_at_max_frames():
    assert extract_windows("full", 200, (), max_frames=129) == (Window(0, 129),)
    assert extract_windows("full", 47, ()) == (Window(0, 45),)


def test_unknown_mode_is_refused_naming_the_vocabulary():
    with pytest.raises(ValueError, match="head\\|chunk\\|slide\\|uniform\\|full"):
        extract_windows("image", 10, (1,))


def test_item_suffix_carries_position_and_length():
    assert window_item_suffix(Window(26, 25)) == "00026-025"


# ------------------------------------------------- the oracle cross-check (measured arithmetic)


def test_the_kaboom_oracle_batch_line_arithmetic_reproduces():
    """The wan oracle run's own cost print said: stills=image:1x1=1; appearance=head:2x1=2;
    motion=uniform:2x1=2 -> Images x1, Videos x4. Reproduce the video half from the config's
    declared modes, read from configs/wan21_kaboom.example.yaml verbatim: appearance = head over
    target_frames [1, 21] (2 windows); motion = uniform [45] frame_sample 2 (2 windows).
    2 + 2 = the x4 per video."""
    appearance = extract_windows("head", 81, round_target_frames([1, 21]))
    motion = extract_windows("uniform", 81, round_target_frames([45]), frame_sample=2)
    assert len(appearance) == 2 and len(motion) == 2
    assert motion == (Window(0, 45), Window(36, 45))  # first and last possible 45f window
