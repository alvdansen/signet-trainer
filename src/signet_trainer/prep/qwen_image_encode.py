"""prep.qwen_image_encode — the base Qwen-Image (T2I, family #5) encode decisions.

⚠ STATUS: **UNVALIDATED-ON-WEIGHTS** — same gate as the rest of family #5.

What is OWNED here vs REUSED from ``prep/qwen_edit_encode``
-----------------------------------------------------------
The VAE side is ARCH-SHARED (same ``AutoencoderKLQwenImage``, same pixel range, same posterior
choice), so the image/latent path REUSES qwen_edit's public functions — ``prepare_qwen_edit_image``,
``encode_qwen_edit_target_latents``, ``qwen_edit_vae_latent_stats`` — rather than copying them:
they are public module surface (imported by ``modal/fns.py``), not the cross-family PRIVATE
helpers the house doctrine fences.

The TEXT side is where the two families genuinely diverge, and it is owned here in full:

* **Base Qwen-Image is TEXT-ONLY.** The pipeline tokenizes with a plain ``Qwen2Tokenizer`` and
  calls the encoder WITHOUT ``pixel_values``/``image_grid_thw`` (diffusers
  ``pipeline_qwenimage.py::_get_qwen_prompt_embeds``; ai-toolkit goes further and deletes the
  vision tower outright, ``qwen_image.py:152``). qwen_edit's encoder call is the exact opposite —
  its vision half is load-bearing.
* **A different template at a different drop index.** Base: the "Describe the image…" system
  prompt with ``drop_idx = 34``. Edit: the VL edit template at ``START_IDX = 64``. Copying either
  into the other family silently mis-drops the prefix — same dtype, plausible embeddings, no error.
* **The drop index is runtime-ASSERTED, not trusted** (:func:`assert_qwen_image_template_parity`):
  the 34 must equal the live tokenizer's count for the template prefix, so a diffusers/tokenizer
  drift becomes a loud in-container failure instead of a silently mis-sliced conditioning.

The EMPTY-caption payload
-------------------------
Written once per preprocess run at the output ROOT (:data:`QWEN_IMAGE_EMPTY_CAPTION_FILENAME`),
deliberately OUTSIDE the two paired source dirs — ``PrecomputedDataset`` pairs sources by rel
path, and a file present under one source only would break pairing. This payload is what makes
``qwen_image.caption_dropout_rate`` REAL on this family (the config field documents the
divergence from qwen_edit's outright refusal): dropout SWAPS the caption for this encoded empty
string, never zeroes.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import torch

# The recognized no-grad MARKER (h3_grad_contract.py:90) — imported under its own name, not
# aliased, for the reason prep/qwen_edit_encode.py:127-138 records: the guard recognizes the
# decorator NAME, and a local alias would leave every forward site in this module unmarked.
from signet_trainer.prep.h3_grad_contract import h3_no_grad

logger = logging.getLogger(__name__)

__all__ = [
    "QWEN_IMAGE_CONDITIONS_DIR",
    "QWEN_IMAGE_EMPTY_CAPTION_FILENAME",
    "QWEN_IMAGE_LATENTS_DIR",
    "QWEN_IMAGE_PRECOMPUTED_DIRS",
    "QWEN_IMAGE_PROMPT_TEMPLATE",
    "QWEN_IMAGE_PROMPT_TEMPLATE_START_IDX",
    "QWEN_IMAGE_TOKENIZER_MAX_LENGTH",
    "QWEN_IMAGE_CORPUS_SUFFIXES",
    "assert_qwen_image_cache_complete",
    "assert_qwen_image_template_parity",
    "encode_qwen_image_text_conditions",
    "qwen_image_source_rows",
    "qwen_image_text_cache_key",
    "write_qwen_image_precomputed",
]

#: The TWO precomputed sources (no control block — contrast ``QWEN_EDIT_PRECOMPUTED_DIRS``'s three).
QWEN_IMAGE_LATENTS_DIR: str = "qwen_image_latents"
QWEN_IMAGE_CONDITIONS_DIR: str = "qwen_image_conditions"
QWEN_IMAGE_PRECOMPUTED_DIRS: tuple[str, ...] = (
    QWEN_IMAGE_LATENTS_DIR,
    QWEN_IMAGE_CONDITIONS_DIR,
)

#: The empty-caption payload, at the output ROOT — outside the paired dirs on purpose (see module
#: docstring). One file per preprocess run; the train arm loads it when caption_dropout_rate > 0.
QWEN_IMAGE_EMPTY_CAPTION_FILENAME: str = "qwen_image_empty_caption.pt"

#: The BASE prompt template, verbatim from diffusers ``pipeline_qwenimage.py``'s ``__init__``
#: (``self.prompt_template_encode``; read at 0.40.0 and identical in spirit to the pinned
#: QWEN_DIFFUSERS_SHA — :func:`assert_qwen_image_template_parity` makes any drift loud rather than
#: trusted). NOT the edit-plus template: this one instructs a plain description and carries no
#: ``<|vision_start|>`` block anywhere.
QWEN_IMAGE_PROMPT_TEMPLATE: str = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, "
    "quantity, text, spatial relationships of the objects and background:<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)

#: ``self.prompt_template_encode_start_idx`` — the token count of the template PREFIX (everything
#: before the ``{}`` payload), dropped from the encoded stream. Base = 34; Edit = 64.
QWEN_IMAGE_PROMPT_TEMPLATE_START_IDX: int = 34

#: ``self.tokenizer_max_length`` (the pipeline tokenizes at ``max_length + drop_idx``).
QWEN_IMAGE_TOKENIZER_MAX_LENGTH: int = 1024

_QWEN_IMAGE_CACHE_KEY_KEY: str = "qwen_image_text_cache_key"
QWEN_IMAGE_TEXT_PAYLOAD_VERSION: int = 1
QWEN_IMAGE_TEXT_PAYLOAD_VERSION_KEY: str = "qwen_image_text_payload_version"


def assert_qwen_image_template_parity(tokenizer: Any) -> str:
    """Prove, on the LIVE tokenizer, that the transcribed drop index matches the template prefix.

    ``drop_idx`` and the template were transcribed from diffusers at a different version than the
    image pins (venv 0.40.0 vs QWEN_DIFFUSERS_SHA ~0.36). The two have been stable, but "stable"
    is a claim and this is a check: the pipeline's drop removes exactly the template prefix
    (system block through ``<|im_start|>user\\n``), so the prefix must tokenize to exactly
    ``QWEN_IMAGE_PROMPT_TEMPLATE_START_IDX`` tokens. A drift mis-slices EVERY conditioning by a
    constant — same dtype, plausible embeddings, no error anywhere downstream — which is why this
    refuses loudly in-container instead of trusting the transcription.
    """
    prefix = QWEN_IMAGE_PROMPT_TEMPLATE.split("{}")[0]
    ids = tokenizer(prefix, return_tensors=None)["input_ids"]
    count = len(ids)
    if count != QWEN_IMAGE_PROMPT_TEMPLATE_START_IDX:
        raise RuntimeError(
            f"[qwen-image-encode] template-parity FAILED: the template prefix tokenizes to "
            f"{count} token(s) on the mounted tokenizer, but the transcribed drop index is "
            f"{QWEN_IMAGE_PROMPT_TEMPLATE_START_IDX}. The pipeline drops exactly the prefix, so "
            f"this mismatch would mis-slice every conditioning by {count - QWEN_IMAGE_PROMPT_TEMPLATE_START_IDX} "
            f"token(s) with no downstream error. Either the tokenizer under the pipeline root is "
            f"not base Qwen-Image's, or diffusers changed the template at the pinned SHA — "
            f"re-transcribe both constants from the mounted snapshot before encoding anything."
        )
    return (
        f"[qwen-image-encode] template parity OK — prefix tokenizes to {count} == drop_idx "
        f"{QWEN_IMAGE_PROMPT_TEMPLATE_START_IDX} on the live tokenizer."
    )


def qwen_image_text_cache_key(*, caption: str, text_encoder_id: str) -> str:
    """The re-encode skip key. No control identities on this family — caption + encoder + the
    template constants ARE the full identity of a text payload."""
    h = hashlib.sha256()
    for part in (
        caption,
        text_encoder_id,
        QWEN_IMAGE_PROMPT_TEMPLATE,
        str(QWEN_IMAGE_PROMPT_TEMPLATE_START_IDX),
        str(QWEN_IMAGE_TOKENIZER_MAX_LENGTH),
        str(QWEN_IMAGE_TEXT_PAYLOAD_VERSION),
    ):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def qwen_image_text_cache_is_current(payload: Any, key: str) -> bool:
    """True when a cached conditions payload carries exactly this cache key."""
    return isinstance(payload, dict) and payload.get(_QWEN_IMAGE_CACHE_KEY_KEY) == str(key)


@h3_no_grad
def encode_qwen_image_text_conditions(
    text_encoder: Any,
    tokenizer: Any,
    caption: str,
    *,
    cache_key: str,
    drop_idx: int = QWEN_IMAGE_PROMPT_TEMPLATE_START_IDX,
    max_length: int = QWEN_IMAGE_TOKENIZER_MAX_LENGTH,
) -> dict[str, Any]:
    """Run the text encoder over the templated caption -> the ``qwen_image_conditions/`` payload.

    Transcribes ``QwenImagePipeline._get_qwen_prompt_embeds`` for the ONE-sample case::

        txt    = template.format(caption)
        tokens = tokenizer(txt, max_length=max_length + drop_idx, padding=True, truncation=True)
        out    = text_encoder(input_ids, attention_mask, output_hidden_states=True)
        hidden = out.hidden_states[-1]              # the LAST hidden state
        hidden = hidden[mask.bool()][drop_idx:]     # masked-select, then the 34-token prefix drop

    ⛔ **NO vision inputs.** The base pipeline never passes ``pixel_values``/``image_grid_thw`` —
    the exact opposite of ``encode_qwen_edit_text_conditions``, whose vision half is load-bearing.
    ai-toolkit's base arch deletes the vision tower outright (``qwen_image.py:152``); here the
    tower may stay resident, it is simply never fed.

    ⚠ ``hidden_states[-1]`` — the LAST layer, same as Edit, unlike H3's interior layer.

    Returns the ``qwen_image_conditions/`` payload: ``prompt_embeds`` / ``prompt_embeds_mask`` are
    the two keys ``conditioning/qwen_image._text_payload`` reads first; the rest is provenance.
    """
    presentation = QWEN_IMAGE_PROMPT_TEMPLATE.format(caption)
    tokens = tokenizer(
        presentation,
        max_length=int(max_length) + int(drop_idx),
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = tokens.get("input_ids")
    attention_mask = tokens.get("attention_mask")
    if input_ids is None or attention_mask is None:
        raise RuntimeError(
            "[qwen-image-encode] the tokenizer returned no input_ids/attention_mask — refusing to "
            "guess at the conditioning."
        )

    device = getattr(text_encoder, "device", None)
    if device is not None:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
    outputs = text_encoder(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
    )
    hidden_states = getattr(outputs, "hidden_states", None)
    if hidden_states is None:
        raise RuntimeError(
            "[qwen-image-encode] the text encoder returned no hidden_states — it must be called "
            "with output_hidden_states=True (pipeline_qwenimage.py::_get_qwen_prompt_embeds)."
        )
    hidden = hidden_states[-1]
    if hidden.dim() == 3:
        hidden = hidden[0]
    mask = attention_mask.to(hidden.device)
    if mask.dim() == 2:
        mask = mask[0]

    selected = hidden[mask.bool()]
    if int(selected.shape[0]) <= int(drop_idx):
        raise RuntimeError(
            f"[qwen-image-encode] the encoded presentation is {int(selected.shape[0])} valid "
            f"token(s), which does not survive the {drop_idx}-token prefix drop. A sequence this "
            f"short means the template was not applied, or a different tokenizer is mounted. "
            f"Refusing to write an empty or negative conditioning."
        )
    embeds = selected[int(drop_idx) :].detach().to("cpu")
    # ONES over the KEPT length, exactly as the pipeline builds it — never sliced from the
    # tokenizer's mask, which covers the pre-drop stream and differs by a constant.
    attention = torch.ones(int(embeds.shape[0]), dtype=torch.int64)

    return {
        QWEN_IMAGE_TEXT_PAYLOAD_VERSION_KEY: QWEN_IMAGE_TEXT_PAYLOAD_VERSION,
        _QWEN_IMAGE_CACHE_KEY_KEY: str(cache_key),
        # The two keys conditioning/qwen_image._text_payload looks for FIRST.
        "prompt_embeds": embeds.unsqueeze(0),
        "prompt_embeds_mask": attention.unsqueeze(0),
        "drop_idx": int(drop_idx),
        "tokenized_length": int(input_ids.shape[-1]),
        "text_length": int(embeds.shape[0]),
    }


def write_qwen_image_precomputed(
    output_root: str | Path,
    rel_path: str | Path,
    *,
    target: dict[str, Any] | None = None,
    text: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Write the provided payloads under the TWO ``qwen_image_``-prefixed sources at the SAME rel.

    Same pairing contract as the qwen_edit writer: ``PrecomputedDataset`` pairs sources by
    RELATIVE PATH, a missing file silently drops the whole sample, and
    :func:`assert_qwen_image_cache_complete` closes the stage. Payload shape is validated on the
    way in — a latent payload must carry ``latents``/``num_frames``/``height``/``width``; a text
    payload must carry ``prompt_embeds``/``prompt_embeds_mask``.
    """
    root = Path(output_root)
    rel = Path(rel_path)
    if rel.is_absolute():
        raise ValueError(
            f"[qwen-image-encode] rel_path must be relative to the precomputed root, got {rel}."
        )
    if rel.suffix != ".pt":
        rel = rel.with_suffix(".pt")

    written: dict[str, Path] = {}
    for dir_name, payload in (
        (QWEN_IMAGE_LATENTS_DIR, target),
        (QWEN_IMAGE_CONDITIONS_DIR, text),
    ):
        if payload is None:
            continue
        if not isinstance(payload, dict):
            raise TypeError(
                f"[qwen-image-encode] {dir_name}/ payloads must be dicts, got "
                f"{type(payload).__name__}."
            )
        required = (
            ("latents", "num_frames", "height", "width")
            if dir_name == QWEN_IMAGE_LATENTS_DIR
            else ("prompt_embeds", "prompt_embeds_mask")
        )
        missing = [key for key in required if key not in payload]
        if missing:
            raise ValueError(
                f"[qwen-image-encode] {dir_name}/ payload is missing {missing} — a partial payload "
                f"reads as a plausible tensor of the wrong shape downstream, not as an error."
            )
        destination = root / dir_name / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, destination)
        written[dir_name] = destination

    logger.info("[qwen-image-encode] wrote %d source(s) for %s -> %s", len(written), rel, root)
    return written


def assert_qwen_image_cache_complete(
    output_root: str | Path, rel_paths: list[str]
) -> str:
    """The LOUD-FAILURE guard: both sources must hold exactly the manifest's rel set.

    ``PrecomputedDataset`` pairs by rel path and a missing file silently drops the whole sample
    from the index — the same reason ``assert_qwen_edit_cache_complete`` exists, over two dirs
    instead of three.
    """
    root = Path(output_root)
    expected = {str(Path(rel).with_suffix(".pt")).replace("\\", "/") for rel in rel_paths}
    problems: list[str] = []
    for dir_name in QWEN_IMAGE_PRECOMPUTED_DIRS:
        base = root / dir_name
        found = (
            {str(p.relative_to(base)).replace("\\", "/") for p in base.rglob("*.pt")}
            if base.is_dir()
            else set()
        )
        missing = sorted(expected - found)
        extra = sorted(found - expected)
        if not found:
            problems.append(f"{dir_name}/ produced ZERO files")
        if missing:
            problems.append(f"{dir_name}/ is missing {len(missing)} rel(s), e.g. {missing[:3]}")
        if extra:
            problems.append(f"{dir_name}/ has {len(extra)} unexpected rel(s), e.g. {extra[:3]}")
    if problems:
        raise RuntimeError(
            "[qwen-image-encode] cache INCOMPLETE — "
            + "; ".join(problems)
            + ". PrecomputedDataset pairs sources by rel path and silently drops any sample "
            "missing from either source, so an incomplete cache trains on a silently smaller "
            "dataset rather than raising."
        )
    return f"{len(expected)} sample(s) x {len(QWEN_IMAGE_PRECOMPUTED_DIRS)} source(s)"


#: The still-image corpus suffixes a ``kind: image`` source globs (musubi's own set for image
#: directories, minus formats PIL cannot open without plugins).
QWEN_IMAGE_CORPUS_SUFFIXES: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")


def qwen_image_source_rows(directory: str, caption_extension: str = ".txt") -> list[dict[str, str]]:
    """Enumerate a ``kind: image`` source directory into manifest-shaped rows.

    The per-source counterpart of the metadata.jsonl walk: each corpus image pairs with a sidecar
    caption file (``<stem><caption_extension>``, musubi's image-dataset convention) and becomes a
    ``{"media_path": <rel>, "caption": <sidecar text>}`` row — the SAME row shape
    ``_h3_manifest_rows`` yields, so the encode phases run unchanged over either origin.

    ⚠ DIVERGENCE FROM MUSUBI, deliberate: musubi silently DROPS an image without a caption at
    glob time (the corpus member contributes nothing at a perfectly ordinary loss). Here a missing
    sidecar ABORTS, naming the files — a declared corpus member that cannot train is an error, not
    a warning. An empty directory (or one with no recognized image) aborts for the same reason.
    """
    root = Path(directory)
    if not root.is_dir():
        raise RuntimeError(
            f"[qwen_image_preprocess] source directory {directory!r} does not exist on the "
            f"Volume — the path is carried as data and checked here, where it is mounted."
        )
    media = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in QWEN_IMAGE_CORPUS_SUFFIXES
    )
    if not media:
        raise RuntimeError(
            f"[qwen_image_preprocess] source directory {directory!r} holds no corpus image "
            f"({'/'.join(QWEN_IMAGE_CORPUS_SUFFIXES)}) — an empty source would contribute zero "
            f"samples at a perfectly ordinary loss."
        )
    rows: list[dict[str, str]] = []
    missing: list[str] = []
    for m in media:
        sidecar = m.with_suffix(caption_extension)
        rel = m.relative_to(root).as_posix()
        if not sidecar.is_file():
            missing.append(rel)
            continue
        rows.append(
            {"media_path": rel, "caption": sidecar.read_text(encoding="utf-8").strip()}
        )
    if missing:
        shown = ", ".join(missing[:10]) + (" …" if len(missing) > 10 else "")
        raise RuntimeError(
            f"[qwen_image_preprocess] {len(missing)} corpus image(s) in {directory!r} have no "
            f"{caption_extension} caption sidecar: {shown}. musubi would silently DROP these; "
            f"here a declared corpus member that cannot train is an error. Add the sidecars or "
            f"remove the images."
        )
    return rows
