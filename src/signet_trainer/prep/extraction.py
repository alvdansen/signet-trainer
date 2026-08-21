"""prep.extraction — musubi-style bucketing + frame-extraction arithmetic, transcribed.

Import tier: CONFINED — stdlib + ``math`` only. Pure arithmetic over ints; no decode, no torch.
The decode/resize/encode work happens in the per-family preprocess arms; THIS module is the single
home for the window/bucket DECISIONS, so every family extracts identically and a test can pin the
semantics without a container.

TRANSCRIPTION SOURCE — kohya-ss/musubi-tuner @ ``8934cfb`` (the EXACT pin the signet wan oracle
run trained under; checkout mirrored at the transcription date). Cited per-function as
``musubi <file>:<lines>``. Where signet's native loop deliberately diverges (``num_repeats`` as a
mixture proportion, not an epoch run-length), the divergence is stated at the site — nothing here
silently re-interprets a musubi term.

The semantics that bite (each is a test case in ``tests/test_extraction.py``):

* buckets are FLOOR-to-x16 and AREA-CAPPED, never area-exact, with BOTH orientations generated;
* bucket assignment is nearest LINEAR aspect ratio, area-blind;
* fit is COVER + CENTER-CROP, never letterbox;
* ``target_frames`` is rounded to the N*4+1 law and THEN de-duplicated — ``[24, 25]`` collapses
  to ``[21, 25]`` and ``[25, 26, 27, 28]`` to ``[25]``, silently changing item counts;
* ``head`` alone truncates the DECODE to ``max(target_frames)``;
* ``uniform`` with ``frame_sample == 1`` is silently rewritten to ``head``; on short clips
  ``uniform`` emits DUPLICATE windows (same start) that collapse to one cache item;
* ``chunk`` with ``1 in target_frames`` turns every frame into an item.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "FRAME_LAW_STRIDE",
    "RESOLUTION_STEP",
    "Window",
    "assign_bucket",
    "cover_center_crop",
    "enumerate_buckets",
    "extract_windows",
    "head_decode_limit",
    "round_target_frames",
    "window_item_suffix",
]

#: musubi ``bucket.py:42`` — ``RESOLUTION_STEPS_WAN = 16`` (VAE spatial /8 x patch 2). The same 16
#: for every video arch this port serves.
RESOLUTION_STEP: int = 16

#: musubi ``image_video_dataset.py:628`` — "all architectures require frames to be divisible by
#: 4"; the temporal VAE stride, with the special first frame giving the N*4+1 law.
FRAME_LAW_STRIDE: int = 4


def _floor_to(n: int, d: int) -> int:
    """musubi ``media_utils.py:97-98`` ``divisible_by`` — FLOOR, never round up."""
    return n - n % d


def enumerate_buckets(
    width: int, height: int, *, step: int = RESOLUTION_STEP
) -> tuple[tuple[int, int], ...]:
    """The enumerated bucket set for an AREA budget ``width*height``.

    Transcribed from musubi ``bucket.py:93-102``::

        sqrt_size = int(sqrt(area))
        min_size  = floor16(sqrt_size // 2)
        for w in range(min_size, sqrt_size + 16, 16):
            h = floor16(area // w)          # floor -> every bucket has area <= budget
            add (w, h) and (h, w)
        dedup, sort

    ``resolution: [W, H]`` is consumed ONLY as the area — the specific W/H pair an operator wrote
    does not itself become a bucket unless the enumeration happens to produce it.

    ``step`` parameterizes the resolution law per family: 16 (the default) is musubi's Wan
    step; LTX requires 32 (``parse_resolution_buckets``: W,H % 32 — see
    notes/LTX_PREPROCESS_CONTRACT.md). The enumeration arithmetic is IDENTICAL — only the
    floor grid changes.
    """
    area = int(width) * int(height)
    if area <= 0:
        raise ValueError(f"invalid area budget {width}x{height}: must be positive.")
    if step < 1:
        raise ValueError(f"invalid resolution step {step}.")
    sqrt_size = int(math.sqrt(area))
    min_size = _floor_to(sqrt_size // 2, step)
    if min_size <= 0:
        raise ValueError(
            f"area budget {width}x{height} is too small to enumerate x{step} buckets "
            f"(sqrt {sqrt_size} -> min size {min_size})."
        )
    buckets: set[tuple[int, int]] = set()
    for w in range(min_size, sqrt_size + step, step):
        h = _floor_to(area // w, step)
        if h > 0:
            buckets.add((w, h))
            buckets.add((h, w))
    return tuple(sorted(buckets))


def assign_bucket(
    src_width: int, src_height: int, buckets: tuple[tuple[int, int], ...]
) -> tuple[int, int]:
    """Nearest LINEAR aspect-ratio bucket — musubi ``bucket.py:107-121``.

    ``argmin(|w_b/h_b - w_src/h_src|)`` over the enumerated set. LINEAR difference, not
    log-ratio, and AREA-BLIND — a 4000x3000 and a 40x30 source land in the same bucket. Ties
    resolve to the first (sorted) bucket, which is deterministic because the set is sorted.
    """
    if src_width <= 0 or src_height <= 0:
        raise ValueError(f"invalid source size {src_width}x{src_height}.")
    if not buckets:
        raise ValueError("no buckets to assign into.")
    src_ar = src_width / src_height
    return min(buckets, key=lambda b: abs(b[0] / b[1] - src_ar))


def cover_center_crop(
    src_width: int, src_height: int, bucket_width: int, bucket_height: int
) -> tuple[tuple[int, int], tuple[int, int, int, int]]:
    """COVER + CENTER-CROP geometry — musubi ``media_utils.py:101-137``.

    ``scale = max(bw/w, bh/h)``; resize to ``(round(w*scale), round(h*scale))``; center-crop to
    exactly ``(bw, bh)``. Returns ``((resize_w, resize_h), (left, top, right, bottom))`` so the
    arm applies the exact transform this module priced. Aspect is preserved only up to the bucket
    choice — the residual is CROPPED, never padded.
    """
    scale = max(bucket_width / src_width, bucket_height / src_height)
    resize_w = round(src_width * scale)
    resize_h = round(src_height * scale)
    left = (resize_w - bucket_width) // 2
    top = (resize_h - bucket_height) // 2
    return (resize_w, resize_h), (left, top, left + bucket_width, top + bucket_height)


def round_target_frames(
    target_frames: list[int] | tuple[int, ...], *, stride: int = FRAME_LAW_STRIDE
) -> tuple[int, ...]:
    """The N*4+1 law applied to ``target_frames`` — musubi ``image_video_dataset.py:644-659``.

    ``sorted(set(...))`` then ``f -> (f-1)//4*4 + 1`` (a FLOOR to the nearest N*4+1: 26 -> 25,
    24 -> 21), then dedup + sort again. ⚠ The round-then-dedup ORDER is the trap: ``[24, 25]``
    collapses to ``[21, 25]`` and ``[25, 26, 27, 28]`` to ``[25]`` — item counts change silently
    upstream, so this port refuses nothing but RETURNS the collapsed tuple exactly as musubi
    computes it; the caller's census is where a collapse becomes visible.

    ``stride`` parameterizes the temporal law per family: 4 (the default) is Wan's VAE
    stride (N*4+1); LTX's is 8 (N*8+1 — ``parse_resolution_buckets``: F % 8 == 1). Same
    floor, same round-then-dedup collapse semantics on either grid.
    """
    rounded = []
    for f in sorted(set(int(f) for f in target_frames)):
        if f < 1:
            raise ValueError(
                f"invalid target frame {f}: musubi's rounding ((f-1)//4*4+1) produces garbage "
                f"below 1 and the upstream code does not guard it — this port does."
            )
        rounded.append((f - 1) // stride * stride + 1)
    return tuple(sorted(set(rounded)))


def head_decode_limit(target_frames: tuple[int, ...]) -> int:
    """``head`` ALONE truncates the decode — musubi ``image_video_dataset.py:669-671`` sets the
    datasource end frame to ``max(target_frames)``. Every other mode decodes the full clip."""
    if not target_frames:
        raise ValueError("empty target_frames.")
    return max(target_frames)


@dataclass(frozen=True)
class Window:
    """One extraction window: ``start`` frame (crop position) and ``length`` in pixel frames."""

    start: int
    length: int


def extract_windows(
    mode: str,
    frame_count: int,
    target_frames: tuple[int, ...],
    *,
    frame_stride: int = 1,
    frame_sample: int = 1,
    max_frames: int = 129,
    frame_law_stride: int = FRAME_LAW_STRIDE,
) -> tuple[Window, ...]:
    """The per-mode window table — musubi ``image_video_dataset.py:741-771``, verbatim semantics.

    ``frame_count`` is N, the decoded frame count (for ``head``, the CALLER must have already
    applied :func:`head_decode_limit` — the truncation lives at decode, not here, exactly as
    upstream). ``target_frames`` must already be rounded (:func:`round_target_frames`).

    Mode semantics (T = target_frames, S = frame_stride, K = frame_sample):

    * ``head``    — ``(0, f)`` for each ``f in T`` with ``N >= f``.
    * ``chunk``   — for each ``f``: ``(i, f)`` for ``i = 0, f, 2f, ...`` while ``i + f <= N``.
      ⚠ ``1 in T`` turns EVERY frame into an item (docs/dataset_config.md:297-298 warns).
    * ``slide``   — for each ``f`` with ``N >= f``: ``(i, f)`` for ``i in range(0, N-f+1, S)``.
    * ``uniform`` — for each ``f`` with ``N >= f``: ``K`` starts at ``linspace(0, N-f, K)`` cast
      to int. ⚠ ``K == 1`` is silently rewritten to ``head`` upstream
      (``image_video_dataset.py:666-668``) — reproduced here, not "fixed". ⚠ On short clips
      linspace emits DUPLICATE integer starts; upstream keeps them (identical cache paths encode
      twice, land once) — this port DEDUPLICATES while preserving order and the caller's census
      reports the collapse, which is the same on-disk outcome made visible.
    * ``full``    — a single ``(0, (min(N, max_frames) - 1)//4*4 + 1)`` window
      (``image_video_dataset.py:765-769`` applies the frame law here directly).

    ``frame_stride`` is consumed ONLY by ``slide``; ``frame_sample`` ONLY by ``uniform``;
    ``max_frames`` ONLY by ``full`` — same exclusivity as upstream (defaults transcribed from
    ``config_utils.py:71``).
    """
    if frame_count < 1:
        raise ValueError(f"invalid frame_count {frame_count}.")
    if mode == "uniform" and frame_sample == 1:
        mode = "head"  # the silent upstream rewrite, reproduced deliberately

    windows: list[Window] = []
    if mode == "head":
        for f in target_frames:
            if frame_count >= f:
                windows.append(Window(0, f))
    elif mode == "chunk":
        for f in target_frames:
            i = 0
            while i + f <= frame_count:
                windows.append(Window(i, f))
                i += f
    elif mode == "slide":
        if frame_stride < 1:
            raise ValueError(f"invalid frame_stride {frame_stride}.")
        for f in target_frames:
            if frame_count >= f:
                for i in range(0, frame_count - f + 1, frame_stride):
                    windows.append(Window(i, f))
    elif mode == "uniform":
        if frame_sample < 1:
            raise ValueError(f"invalid frame_sample {frame_sample}.")
        for f in target_frames:
            if frame_count >= f:
                span = frame_count - f
                seen: set[int] = set()
                for k in range(frame_sample):
                    start = int(span * k / (frame_sample - 1)) if frame_sample > 1 else 0
                    if start not in seen:  # the duplicate-window collapse, made explicit
                        seen.add(start)
                        windows.append(Window(start, f))
    elif mode == "full":
        f = (min(frame_count, max_frames) - 1) // frame_law_stride * frame_law_stride + 1
        windows.append(Window(0, f))
    else:
        raise ValueError(
            f"unknown extraction mode {mode!r}: expected head|chunk|slide|uniform|full "
            f"(musubi image_video_dataset.py:741-771; there is no 'image' mode upstream — "
            f"signet's ExtractionMode.IMAGE is the still-image corpus marker and never reaches "
            f"this function)."
        )
    return tuple(windows)


def window_item_suffix(window: Window) -> str:
    """The per-window item-identity suffix — musubi ``image_video_dataset.py:773-797`` keys an
    item as ``{body}_{crop_pos:05d}-{target_frame:03d}``; both the position and the length are in
    the key, so windows never collide across modes."""
    return f"{window.start:05d}-{window.length:03d}"
