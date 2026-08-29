"""train.run_provenance — the run's ``provenance.json``, written next to its checkpoints.

Why this exists: a LoRA adapter carries no record of the TEXT CONTEXT it was trained against, and
that context is not optional trivia — an adapter trained on pre-connector features must be SAMPLED on
pre-connector features, and one trained with ``training.apply_text_connector: true`` must be sampled
with the connector applied. Mixing them is silent: shapes are identical ``[B, 1024, 4096]`` either
way (the connector is dim->dim residual), only the values and the padding SIDE differ. A sampler
running ``--context auto`` reads this file rather than guessing.

Written on BOTH LTX arms and in BOTH flag states, BEFORE the loop starts and BEFORE the first volume
commit — same commit-or-vanish discipline as ``data/cache_provenance.write_provenance``: a file
written after the last commit vanishes with the container.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

#: The filename, lowercase, deliberately distinct from the dataset cache's ``PROVENANCE.json`` so a
#: glob for one can never pick up the other.
RUN_PROVENANCE_FILENAME = "provenance.json"


def write_run_provenance(
    checkpoint_dir: str | Path,
    *,
    text_context: str,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Stamp ``<checkpoint_dir>/provenance.json`` with the run's text-context mode.

    Args:
        checkpoint_dir: the run's checkpoint root (``CHECKPOINTS_DIR / config.output_dir``). Created
            if it does not exist — this runs BEFORE the first checkpoint save.
        text_context: ``"post-connector"`` or ``"pre-connector"``
            (``train.text_connector.TEXT_CONTEXT_POST`` / ``_PRE``). Any other value is refused: a
            free-form string here would be read by a sampler that cannot interpret it.
        extra: additional keys merged into the record (family, generation, output_dir, ...).

    Returns:
        The path written.
    """
    from signet_trainer.train.text_connector import (  # noqa: PLC0415 — avoid a module-load cycle
        TEXT_CONTEXT_POST,
        TEXT_CONTEXT_PRE,
    )

    if text_context not in (TEXT_CONTEXT_PRE, TEXT_CONTEXT_POST):
        raise ValueError(
            f"text_context must be {TEXT_CONTEXT_PRE!r} or {TEXT_CONTEXT_POST!r}, got "
            f"{text_context!r}. A sampler reading --context auto only understands those two."
        )
    root = Path(checkpoint_dir)
    root.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {"text_context": text_context}
    if extra:
        record.update(extra)
    path = root / RUN_PROVENANCE_FILENAME
    path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    return path


def read_run_provenance(checkpoint_dir: str | Path) -> dict[str, Any] | None:
    """Read ``<checkpoint_dir>/provenance.json``; ``None`` when absent or unparseable.

    ``None`` is the honest answer for every run trained BEFORE this file existed — and every one of
    those was trained pre-connector, because signet never applied it. A caller resolving
    ``--context auto`` should treat ``None`` as ``"pre-connector"`` and SAY that it is inferring.
    """
    path = Path(checkpoint_dir) / RUN_PROVENANCE_FILENAME
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None
