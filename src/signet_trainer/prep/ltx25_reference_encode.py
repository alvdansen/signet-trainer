"""prep.ltx25_reference_encode — per-slot reference encode for the LTX-2.5 arm (Stage 1.5).

The ORDERED multi-reference preprocess loop, extracted from ``modal/fns.py::ltx25_preprocess`` so
it can be proved on CPU, on Windows, with a stub callable. ``modal/fns.py`` imports ``modal`` at
module scope, so every existing proof of that file is an AST/source scan; a loop that decides
*which* upstream call each slot gets, with *which* kwargs, and then refuses on a pairing count, is
too load-bearing to be covered only by a source scan. Hence this module: **stdlib plus the
shared slot-name constants** (``conditioning/strategy.py``, itself torch + stdlib), with the
upstream encoder and the GPU-memory context manager INJECTED. It imports neither ``modal``
nor ``ltx_core``/``ltx_trainer``.

Why every slot gets an explicit call
------------------------------------
Upstream ``process_dataset.preprocess_dataset`` detects roles by COLUMN NAME and encodes what it
recognises itself. Riding that convention is not an option for ordered slots:

* a slot named ``reference_video`` is encoded by the canonical pass at
  ``compute_scaled_resolution_buckets(resolution_buckets, reference_downscale_factor, ...)`` — at
  factor 1 that is the TARGET bucket list, same frame counts. A 1-frame PNG reference against a
  25-frame target bucket then hits ``MediaDataset._get_resolution_bucket_for_item`` ->
  ``[b for b in buckets if b[0] <= 1]`` -> empty -> ``ValueError("No resolution buckets have <= 1
  frames")`` (``process_videos.py:325-327``) inside a DataLoader worker, on a metered A100, AFTER
  the approval gate;
* a ``reference_video_2``-shaped column is not in ``_KNOWN_ROLES`` at all and is silently ignored.

``config/schema.py`` refuses any slot column in that role/alias set at config load, so the canonical
``preprocess_dataset`` call never sees a reference role, and EVERY slot is encoded here instead by
its own explicit ``compute_latents`` call at its OWN bucket geometry.

``main_media_column`` is the load-bearing kwarg
-----------------------------------------------
``compute_latents`` names its outputs
``_output_relative(dataset.main_media_paths[idx]).with_suffix(".pt")`` (``process_videos.py:468,
493-496``). Without ``main_media_column=<the TARGET video column>`` every slot's ``.pt`` would be
named after the REFERENCE file, and ``PrecomputedDataset``'s rel-path pairing
(``data/precomputed.py:217-235``) would drop every sample — a silently empty corpus, not an error.
Upstream passes exactly this kwarg for its own reference pass
(``process_dataset.py:187-201``), so this mirrors the canonical call rather than inventing one.

The count guard
---------------
``PrecomputedDataset`` SKIPS unpaired samples unless ``strict=True``, and
``data.strict_precomputed_pairing`` defaults False — so a slot dir that came out short would train
a silently shrunken corpus. After each slot encode this module counts the slot's ``.pt`` files
against the target ``latents/`` count and refuses, LOUDLY, before ``dataset_vol.commit()`` (the
same posture as the a2v zero-audio guard, ``modal/fns.py:264-278``).
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from signet_trainer.conditioning.strategy import MAX_REFERENCE_SLOTS, REFERENCE_LATENT_DIRS

__all__ = [
    "TARGET_LATENTS_DIR",
    "UPSTREAM_REFERENCE_ROLES",
    "assert_no_upstream_reference_roles",
    "encode_reference_slots",
    "reference_slot_records",
    "slot_latents_dir",
]

#: Upstream roles whose canonical encode writes into a directory an ORDERED SLOT also owns.
#: ``reference_video`` -> ``reference_latents/`` is slot 1's dir exactly
#: (``process_dataset.py:175-201`` at v1.2.0); ``reference_audio`` is listed with it because the
#: ordered slot list owns the whole reference surface on this arm and a half-refusal invites the
#: same question again on the next role.
#:
#: NOT listed, deliberately: ``audio``, ``video_mask``, ``audio_mask``. Their canonical outputs
#: (``audio_latents/``, ``video_masks/``, ``audio_masks/``) collide with no slot dir, so refusing
#: them would reject a dataset that legitimately shares one ``metadata.jsonl`` with a 2.3 workflow
#: -- a false positive, not a closed failure.
UPSTREAM_REFERENCE_ROLES: tuple[str, ...] = ("reference_video", "reference_audio")

#: The target-latent dir the canonical ``preprocess_dataset`` pass writes, and the count every slot
#: dir is compared against. Upstream's own convention (``process_dataset.py`` convention table).
TARGET_LATENTS_DIR = "latents"


def assert_no_upstream_reference_roles(roles: Mapping[str, str]) -> None:
    """Refuse a dataset that carries an upstream reference ROLE while ordered slots are configured.

    The schema already refuses a role NAME as a slot column. This is the other half, and it is a
    property of the DATASET rather than of the config, so it can only be checked container-side:

    ``metadata.jsonl`` may carry ``reference_video`` (or its ``ref_media_path`` alias) as a column
    that is NOT one of the slots. Upstream's convention-based detection then encodes it during the
    canonical ``preprocess_dataset`` pass, at the TARGET buckets, into ``<root>/reference_latents/``
    -- which is **slot 1's directory**. With ``overwrite=False`` slot 1's own ``compute_latents``
    subsequently SKIPS every already-present ``.pt`` (``_is_done``, ``process_videos.py:493-496``),
    so the per-slot count guard sees equal counts and passes, and ``write_provenance`` stamps
    ``ref_1`` over ``reference_video``'s latents. The run then trains slot 1 on the wrong media with
    nothing anywhere reporting it.

    For an F=25 target the collision is loud instead (a 1-frame PNG against the target buckets
    raises "No resolution buckets have <= 1 frames"), but for the F=1 image targets this feature
    exists for it is silent. Refused here: before the canonical pass, before any encode, before any
    Volume commit.

    Args:
        roles: upstream's own ``role -> column`` map, from
            ``_resolve_columns(detect_dataset_columns(metadata_path), "media_path", "caption")``.
    """
    offenders = [(role, roles[role]) for role in UPSTREAM_REFERENCE_ROLES if role in roles]
    if not offenders:
        return
    named = ", ".join(f"{column!r} (role {role!r})" for role, column in offenders)
    raise RuntimeError(
        f"the dataset carries upstream reference-role column(s) {named} while "
        f"conditioning.references declares ordered slots. Upstream's canonical preprocess_dataset "
        f"pass detects those roles BY NAME and encodes them itself -- 'reference_video' lands in "
        f"<root>/reference_latents/, which is ordered slot 1's OWN directory. Slot 1's per-slot "
        f"encode would then skip every already-written .pt (overwrite=False), the per-slot count "
        f"guard would see equal counts and pass, and PROVENANCE.json would record slot 1's column "
        f"over another column's latents -- training the first reference on the wrong media, "
        f"silently, for an F=1 target. Rename the column to a slot column (e.g. 'ref_1'), remove "
        f"it from metadata.jsonl, or drop conditioning.references and use the 2.3 "
        f"single-reference surface."
    )


def slot_latents_dir(index: int) -> str:
    """The latents dir name for slot ``index`` (0-based). Fixed BY INDEX, never config-driven."""
    if not 0 <= index < MAX_REFERENCE_SLOTS:
        raise ValueError(
            f"reference slot index {index} out of range: 0..{MAX_REFERENCE_SLOTS - 1} "
            f"(dirs {list(REFERENCE_LATENT_DIRS)})."
        )
    return REFERENCE_LATENT_DIRS[index]


def reference_slot_records(
    slots: Sequence[tuple[str, int]] | None,
) -> list[dict[str, Any]] | None:
    """Canonical PROVENANCE record for an ordered slot list — ``None`` in, ``None`` out.

    ONE spelling of the ``{column, latents_dir, frames}`` shape, used by BOTH sides of the
    provenance gate (``ltx25_preprocess`` writes it, ``ltx25_train`` compares against it), so the
    write side and the read side can never disagree about the record's shape or the slot->dir
    mapping. Keeping it here (rather than in ``data/cache_provenance.py``) leaves that module
    stdlib-only and ignorant of the dir-name rule: it stores and compares whatever it is handed.
    """
    if slots is None:
        return None
    return [
        {"column": column, "latents_dir": slot_latents_dir(i), "frames": int(frames)}
        for i, (column, frames) in enumerate(slots)
    ]


def _slot_buckets(
    target_buckets: Iterable[tuple[int, int, int]], frames: int
) -> list[tuple[int, int, int]]:
    """The slot's own ``(F, H, W)`` bucket list: the target canvas at THIS slot's frame count.

    De-duplicated with order preserved — a multi-bucket target set that differs only in F
    (``768x352x{25,49,81}``) collapses to ONE slot bucket for a 1-frame image reference, and
    handing upstream three identical buckets would make its bucket picker choose arbitrarily
    among them.
    """
    seen: list[tuple[int, int, int]] = []
    for _f, height, width in target_buckets:
        bucket = (int(frames), int(height), int(width))
        if bucket not in seen:
            seen.append(bucket)
    if not seen:
        raise ValueError(
            "target_buckets is empty: a reference slot's geometry is the TARGET canvas at the "
            "slot's own frame count, so there is nothing to encode against."
        )
    return seen


@contextlib.contextmanager
def _null_context() -> Iterator[None]:
    yield None


def _count_pt(directory: Path) -> int:
    return len(list(directory.rglob("*.pt"))) if directory.is_dir() else 0


def encode_reference_slots(  # noqa: PLR0913 — every argument is an upstream call kwarg
    compute_latents_fn: Callable[..., Any],
    *,
    metadata_path: str,
    main_media_column: str,
    slots: Sequence[tuple[str, int]],
    target_buckets: Sequence[tuple[int, int, int]],
    output_root: str,
    model_path: str,
    video_vae_path: str | None = None,
    device: str = "cuda",
    vae_tiling: bool = True,
    overwrite: bool = False,
    free_gpu_memory_context: Callable[[], Any] | None = None,
) -> list[str]:
    """Encode every ordered reference slot with upstream's OWN ``compute_latents``, then refuse on
    a pairing shortfall. Returns the slot latents dirs, in slot order.

    Args:
        compute_latents_fn: upstream ``process_videos.compute_latents`` (INJECTED so the loop is
            unit-testable with a recording stub — never a hand-ported encoder).
        metadata_path: the ``metadata.jsonl`` the canonical pass just encoded.
        main_media_column: the resolved TARGET video column. Passed as ``main_media_column`` so a
            slot's ``.pt`` is named after the TARGET file and pairs by rel path (see the module
            docstring — this is the difference between a paired cache and a silently empty one).
        slots: ordered ``(column, frames)`` pairs, 1..``MAX_REFERENCE_SLOTS``.
        target_buckets: the run's ``(F, H, W)`` target buckets; each slot is encoded at the same
            canvas with ITS own frame count.
        output_root: ``data.preprocessed_data_root`` — slot ``i`` writes to ``<root>/<dir_i>``.
        model_path / video_vae_path: the checkpoint the video VAE is read from (same values the
            canonical pass used).
        device / vae_tiling / overwrite: passed straight through to ``compute_latents``.
        free_gpu_memory_context: upstream ``ltx_trainer.gpu_utils.free_gpu_memory_context``, wrapped
            around EACH slot call exactly as upstream wraps its own reference pass
            (``process_dataset.py:186``) — every call reloads the VAE, so without it the slots
            accumulate. ``None`` (tests) falls back to a null context.

    Raises:
        ValueError: on a malformed slot list (count / duplicate columns / empty buckets).
        RuntimeError: when a slot dir holds fewer ``.pt`` files than ``latents/`` — refused HERE,
            before the Volume commit, rather than surfacing as a silently shrunken corpus at train
            time (``PrecomputedDataset`` skips unpaired samples unless ``strict``).
    """
    if not 1 <= len(slots) <= MAX_REFERENCE_SLOTS:
        raise ValueError(
            f"encode_reference_slots got {len(slots)} slot(s): 1..{MAX_REFERENCE_SLOTS} are "
            f"supported (dirs are fixed by index: {list(REFERENCE_LATENT_DIRS)})."
        )
    columns = [column for column, _ in slots]
    if len(set(columns)) != len(columns):
        raise ValueError(f"encode_reference_slots got duplicate slot columns: {columns}.")

    ctx = free_gpu_memory_context if free_gpu_memory_context is not None else _null_context
    root = Path(output_root)
    written: list[str] = []

    for index, (column, frames) in enumerate(slots):
        latents_dir = slot_latents_dir(index)
        slot_output = root / latents_dir
        buckets = _slot_buckets(target_buckets, frames)
        print(
            f"[ltx25_preprocess][ref] slot {index + 1}/{len(slots)}: column={column!r} "
            f"frames={frames} -> {slot_output} at buckets {buckets} "
            f"(main_media_column={main_media_column!r})."
        )
        with ctx():
            compute_latents_fn(
                dataset_file=metadata_path,
                video_column=column,
                main_media_column=main_media_column,
                resolution_buckets=buckets,
                output_dir=str(slot_output),
                model_path=model_path,
                video_vae_path=video_vae_path,
                batch_size=1,  # multi-bucket REQUIRES batch_size=1 (per-sample shapes differ).
                device=device,
                vae_tiling=vae_tiling,
                overwrite=overwrite,
            )
        written.append(latents_dir)

    # ---- the loud pairing guard, BEFORE any Volume commit -------------------------------------
    target_count = _count_pt(root / TARGET_LATENTS_DIR)
    for index, latents_dir in enumerate(written):
        slot_count = _count_pt(root / latents_dir)
        if slot_count != target_count:
            raise RuntimeError(
                f"reference slot {index + 1} (column {slots[index][0]!r}) encoded {slot_count} "
                f".pt file(s) into {root / latents_dir} but the target "
                f"{root / TARGET_LATENTS_DIR} holds {target_count} — every slot must carry a "
                f"latent for EVERY target sample or PrecomputedDataset's rel-path pairing silently "
                f"DROPS the unpaired samples (data.strict_precomputed_pairing defaults False), "
                f"training a shrunken corpus behind a config that asks for the whole one. Refusing "
                f"before the dataset Volume commit. Check that every metadata.jsonl row carries a "
                f"readable {slots[index][0]!r} path, then re-run preprocess with "
                f"data.preprocess_overwrite: true."
            )
        print(
            f"[ltx25_preprocess][ref] slot {index + 1} pairing OK — {slot_count} .pt in "
            f"{latents_dir}/ vs {target_count} in {TARGET_LATENTS_DIR}/."
        )
    return written
