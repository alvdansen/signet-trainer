"""Per-source LTX preprocess PLANNING — windows, derived corpus names, buckets, metadata rows.

Import tier: CONFINED — stdlib + :mod:`signet_trainer.prep.extraction` only. Pure planning over
``(rel_path, frame_count, caption)`` tuples; the container-side executor (decode, cut, copy,
canonical encode) consumes the plan.

WHY A PRE-TRIM PLAN EXISTS AT ALL — the upstream contract at the pinned SHA
(``notes/LTX_PREPROCESS_CONTRACT.md``, scout transcription with file:line cites):

* ltx-trainer's ``preprocess_dataset`` has **no per-row frame range** — a metadata row is
  ``{caption, media_path}`` and nothing else, and its only temporal selection is "decode the
  first F frames" (head). musubi's extraction modes (uniform/chunk/slide/full, multi-length
  head) therefore CANNOT be expressed as metadata; they must become **distinct on-disk clip
  files** fed to the canonical tool as ordinary rows. The canonical encoder stays canonical
  (RESEARCH.md Pitfall 1) — signet cuts pixels, upstream encodes them.
* Output naming is purely media-path-derived with NO row index; a duplicated ``media_path``
  silently drops a caption (dict last-writer-wins) and double-encodes the latents. So every
  window gets its OWN derived path (the ``{start:05d}-{length:03d}`` suffix — the same item
  identity musubi mints), and this planner REFUSES derived-name collisions outright (the
  ``clip.mp4`` / ``clip.mov`` stem-collision class).
* Because windows are pre-cut to EXACT lengths, each per-source canonical call gets buckets
  whose F equals a window length — upstream's min-frames filter, silent head-slice and
  image/video mixed-bucket landmines are all neutralized BY CONSTRUCTION (every derived clip
  matches a bucket exactly; an image call carries only its ``(1, H, W)`` bucket).

LTX laws (``parse_resolution_buckets``): W, H % 32 == 0; F % 8 == 1. Frame lengths are validated
by the schema's LTX source arm (8k+1 is a strict subset of SourceSpec's own 4k+1 gate);
``full``-mode lengths are derived here with ``frame_law_stride=8``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Sequence

from signet_trainer.prep.extraction import (
    Window,
    extract_windows,
    window_item_suffix,
)

__all__ = [
    "LTX_FRAME_LAW_STRIDE",
    "LTX_RESOLUTION_STEP",
    "LTX_WINDOW_CLIP_SUFFIX",
    "LtxPlanItem",
    "LtxSourcePlan",
    "plan_ltx_image_source",
    "plan_ltx_video_source",
]

#: LTX's resolution law: every bucket edge % 32 (upstream ``parse_resolution_buckets:898-902``).
LTX_RESOLUTION_STEP: int = 32

#: LTX's temporal law: F % 8 == 1 (upstream ``parse_resolution_buckets:904-908``).
LTX_FRAME_LAW_STRIDE: int = 8

#: Derived window clips are FFV1 in Matroska — lossless RGB, so the pixels upstream encodes are
#: exactly the pixels signet decoded from the source (a lossy intermediate would train on frames
#: the operator never saw). PyAV writes and upstream's ``read_video`` (PyAV) decodes it natively.
LTX_WINDOW_CLIP_SUFFIX: str = ".mkv"


@dataclass(frozen=True)
class LtxPlanItem:
    """One derived corpus member: a cut window of a source clip, or a copied still."""

    src_rel: str
    window: Window | None  # None => still image: COPY, never decode/cut
    out_rel: str
    caption: str


@dataclass(frozen=True)
class LtxSourcePlan:
    """Everything the executor needs for ONE source's canonical call."""

    source_id: str
    buckets: tuple[tuple[int, int, int], ...]  # (F, H, W) — frames FIRST, upstream's order
    items: tuple[LtxPlanItem, ...]

    def metadata_rows(self) -> list[dict[str, str]]:
        """The derived ``metadata.jsonl`` rows, in item order — ``{caption, media_path}`` only,
        which is the ENTIRE schema upstream reads."""
        return [{"caption": item.caption, "media_path": item.out_rel} for item in self.items]


def _refuse_collisions(source_id: str, items: Sequence[LtxPlanItem]) -> None:
    seen: dict[str, str] = {}
    for item in items:
        prior = seen.get(item.out_rel)
        if prior is not None:
            raise ValueError(
                f"source {source_id!r}: derived corpus name {item.out_rel!r} is produced by BOTH "
                f"{prior!r} and {item.src_rel!r}. Upstream naming is purely path-derived — the "
                f"second write silently overwrites the first and one caption is silently dropped "
                f"(the contract's duplicate-media collapse). Rename the colliding source files."
            )
        seen[item.out_rel] = item.src_rel


def plan_ltx_video_source(
    *,
    source_id: str,
    resolution: tuple[int, int],  # (W, H) as the config declares it
    extraction: str,
    target_frames: tuple[int, ...],
    clips: Sequence[tuple[str, int, str]],  # (rel_path, frame_count, caption)
    frame_stride: int = 1,
    frame_sample: int = 1,
    max_frames: int = 129,
) -> LtxSourcePlan:
    """Plan one ``kind: video`` source: windows per clip -> derived names -> exact buckets.

    ``target_frames`` must already satisfy the LTX 8k+1 law (schema-refused otherwise — this
    planner does not silently repair). Buckets are built from the window lengths actually
    EMITTED, frames-first ``(F, H, W)``: a target no clip can satisfy creates no empty bucket,
    and every derived clip matches its bucket exactly.
    """
    width, height = int(resolution[0]), int(resolution[1])
    items: list[LtxPlanItem] = []
    lengths: set[int] = set()
    for rel, frame_count, caption in clips:
        windows = extract_windows(
            extraction,
            int(frame_count),
            tuple(target_frames),
            frame_stride=frame_stride,
            frame_sample=frame_sample,
            max_frames=max_frames,
            frame_law_stride=LTX_FRAME_LAW_STRIDE,
        )
        rel_posix = PurePosixPath(rel)
        for window in windows:
            out_rel = str(
                rel_posix.with_name(
                    f"{rel_posix.stem}_{window_item_suffix(window)}{LTX_WINDOW_CLIP_SUFFIX}"
                )
            )
            items.append(
                LtxPlanItem(src_rel=rel, window=window, out_rel=out_rel, caption=caption)
            )
            lengths.add(window.length)
    if not items:
        raise ValueError(
            f"source {source_id!r}: extraction {extraction!r} over target_frames "
            f"{list(target_frames)} yields ZERO windows from {len(clips)} clip(s) — every clip "
            f"is shorter than every target. An empty source would contribute nothing at a "
            f"perfectly ordinary loss; shrink target_frames or fix the corpus."
        )
    _refuse_collisions(source_id, items)
    buckets = tuple((f, height, width) for f in sorted(lengths))
    return LtxSourcePlan(source_id=source_id, buckets=buckets, items=tuple(items))


def plan_ltx_image_source(
    *,
    source_id: str,
    resolution: tuple[int, int],  # (W, H)
    images: Sequence[tuple[str, str]],  # (rel_path, caption)
) -> LtxSourcePlan:
    """Plan one ``kind: image`` source: stills copied verbatim, ONE ``(1, H, W)`` bucket.

    Copy (not cut): the still enters upstream's own image branch (1-frame item, fps 1.0). The
    per-source call carries ONLY this bucket, so the F=1 min-frames landmine (an F=1 bucket
    disabling the short-video filter for VIDEOS in the same call) cannot arise — there are no
    videos in the call.
    """
    width, height = int(resolution[0]), int(resolution[1])
    items = [
        LtxPlanItem(src_rel=rel, window=None, out_rel=rel, caption=caption)
        for rel, caption in images
    ]
    if not items:
        raise ValueError(
            f"source {source_id!r}: no corpus images offered — an empty source would contribute "
            f"nothing at a perfectly ordinary loss."
        )
    _refuse_collisions(source_id, items)
    return LtxSourcePlan(
        source_id=source_id, buckets=((1, height, width),), items=tuple(items)
    )
