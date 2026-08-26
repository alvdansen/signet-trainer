"""The manifest-side helpers every family's pre-encode shares, in a module ANY runner can import.

Three pure functions -- read the JSONL manifest, derive a sample's cache-relative path, open a
reference image -- that ``modal/fns.py`` owned because the Modal stages were the only callers. They
are not Modal's: ``local/qwen_edit.py`` drives the SAME ``stages/qwen_edit.py`` pre-encode body off
Modal and has to hand it the same three callables, and ``modal/fns.py`` cannot be imported without
the Modal SDK (it builds the app graph and eagerly resolves every ``Secret.from_name``).

They keep their ``_h3_`` names. The prefix is now a misnomer -- ``_h3_manifest_rows``'s own
docstring already records three call sites with three different caption contracts, only one of them
H3 -- but renaming them would touch every call site in ``modal/fns.py`` for cosmetics, inside a PR
whose job is a local runner. ``modal/fns.py`` imports them back under exactly these names, so every
H3 call site, and the structural tests that scan those call sites, are untouched.

⛔ ORDER IS LOAD-BEARING. ``tests/test_h3_manifest_caption_guard.py`` slices this file's source
from the manifest-reader's own ``def`` line to the next one to prove the empty-caption refusal lives
in the manifest-read pass, rather than somewhere reachable only after Qwen3-VL-32B is resident. Keep
the reader and the rel-path deriver adjacent, in that order, and do not spell either ``def`` line
in prose above them -- the slice takes the FIRST occurrence and a mention would capture the
docstring instead of the code.

Pure stdlib + a function-local PIL import: importing this module costs nothing, which is what lets
a $0 refusal path reach it.
"""

from __future__ import annotations

from typing import Any


def _h3_manifest_rows(metadata_path: str, *, require_captions: bool = False) -> list[dict]:
    """Read the JSONL manifest (``data/dataset_file.py``'s writer shape) into a list of dict rows.

    ``require_captions`` gates the empty-caption refusal below. It defaults to ``False`` because
    this helper is shared by three call sites with different caption contracts: ``h3_sample``
    renders from a manifest that never carries captions at all, and ``qwen_edit_preprocess``
    deliberately tolerates empty captions (``row.get``). Only ``h3_preprocess`` — which actually
    feeds captions through the text encoder — passes ``True``.
    """
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    path = Path(metadata_path)
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                row = json.loads(stripped)
                index = len(rows)
                if require_captions and not str(row.get("caption", "")).strip():
                    raise ValueError(
                        f"[h3_preprocess] manifest row {index} ({row.get('media_path')!r}) has an "
                        "empty caption. H3 presents references as <Picture i> and then the prompt "
                        "VERBATIM, so an empty caption conditions on nothing AND tokenizes to zero "
                        "text rows, which the encoder cannot reshape. Refusing before PHASE A rather "
                        "than failing inside it."
                    )
                rows.append(row)
    if not rows:
        raise RuntimeError(
            f"[h3_preprocess] the manifest {metadata_path} is empty — refusing to report a "
            "successful pre-encode over zero samples."
        )
    return rows


def _h3_output_rel(media_path: str) -> Any:
    """Manifest media path -> the rel path naming this sample's four cached outputs.

    Mirrors ``data/mask_encode.py::_output_relative`` verbatim: signet manifests carry ``media_path``
    RELATIVE to the manifest's parent, and ``PrecomputedDataset`` pairs the four H3 sources by that
    same relative path. A divergence here does not raise — the sample is simply absent from the
    index, which is exactly why this is one shared helper rather than four call sites.
    """
    from pathlib import Path  # noqa: PLC0415

    path = Path(media_path)
    rel = Path(*path.parts[1:]) if path.is_absolute() else path
    return rel.with_suffix(".pt")


def _h3_open_reference_image(path: Any) -> Any:
    """Open one reference image as RGB. The D-10-CROP crops are applied to the SOURCE files."""
    from PIL import Image as PILImage  # noqa: PLC0415

    with PILImage.open(path) as handle:
        return handle.convert("RGB")
