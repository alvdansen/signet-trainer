"""train.text_connector — apply the LTX text-embedding connector at TRAIN time (flag-gated).

THE DEFECT THIS FIXES (review/LTX25_SAMPLER_REFUTATION.md §HEADLINE, HIGH confidence)
------------------------------------------------------------------------------------
Upstream caches PRE-connector Gemma features. ``scripts/process_captions.py`` (v1.2.0 :331-341, same
text at signet's 2.3 pin d6053703 :322-330) says so in its own words — *"returns video/audio features
before connector. The connector is applied during training via embeddings_processor"* — and stores
``embeddings_processor.feature_extractor(hidden_states, mask, "left")`` output.

Upstream then applies the connector INSIDE the training step: ``ltx_trainer/trainer.py::_training_step``
(v1.2.0 :367-386) does ``convert_to_additive_mask(mask, dtype)`` ->
``self._embeddings_processor.create_embeddings(video_features, audio_features, additive_mask)`` ->
writes the result back into ``conditions`` -> ONLY THEN calls
``self._training_strategy.prepare_training_inputs(...)``.

It is NOT inside the transformer forward: for the 22B model ``caption_proj_before_connector=True``, so
``_build_caption_projections`` returns ``(None, None)`` (model_configurator.py:204-215) and the
transformer cross-attends over ``context`` exactly as delivered.

signet never made that call (``grep -rn create_embeddings src/signet_trainer`` == 0 before this
module), so every LTX LoRA signet has trained — 2.3 and 2.5 — saw pre-connector, LEFT-padded features.
The decisive tell is the padding SIDE: ``create_embeddings`` re-orders to RIGHT padding
(``_compute_right_pad_order``, embeddings_processor.py:23-38) while the cached files are left-padded
(mask[0]==0, mask[-1]==1).

WHAT THIS MODULE DOES
---------------------
``apply_text_connector`` is the pure, torch-only mirror of trainer.py:367-386, driven through an
injected ``create_embeddings``-shaped callable so ``train/step.py`` keeps its "module-load imports are
torch + stdlib only" contract and CPU tests can stub the processor.

``build_text_connector`` is the Modal-side builder: it loads the REAL frozen ``EmbeddingsProcessor``
from the checkpoint and returns the callable. It is flag-gated (``training.apply_text_connector``,
default False) — with the flag off nothing in this module is ever constructed or called, and every
existing config trains byte-identically to before.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable, Protocol

import torch

#: The two values ``text_context`` can take in a run's ``provenance.json``. A sampler reading
#: ``--context auto`` MUST match the adapter it is sampling: an adapter trained at
#: ``apply_text_connector: false`` has to be sampled with pre-connector context, and vice versa.
TEXT_CONTEXT_PRE = "pre-connector"
TEXT_CONTEXT_POST = "post-connector"


class CreateEmbeddings(Protocol):
    """The exact shape of ``EmbeddingsProcessor.create_embeddings`` (embeddings_processor.py:69-94).

    Returns ``(video_encoded, audio_encoded_or_None, binary_mask)`` where ``binary_mask`` is the
    0/1 int mask of shape ``[B, S]`` — the SAME contract the strategies already convert into their
    ``0 / -inf`` additive mask, so nothing downstream needs to change.
    """

    def __call__(
        self,
        video_features: torch.Tensor,
        audio_features: torch.Tensor | None,
        additive_attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]: ...


def convert_to_additive_mask(attention_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Pure-torch mirror of ``ltx_core.text_encoders.gemma.convert_to_additive_mask`` (:16-20).

    Kept local so ``train/step.py`` never imports ltx_core to run this, and so the CPU tests exercise
    the same arithmetic the Modal path does. The Modal builders below pass UPSTREAM's own function in
    (``upstream_additive_mask()``) so the metered path can never diverge from it; this local copy is
    the fallback used off-Modal.
    """
    return (attention_mask.to(torch.int64) - 1).to(dtype).reshape(
        (attention_mask.shape[0], 1, -1, attention_mask.shape[-1])
    ) * torch.finfo(dtype).max


def apply_text_connector(
    text_conditions: Mapping[str, Any],
    create_embeddings: CreateEmbeddings,
    *,
    device: Any = None,
    to_additive_mask: Callable[[torch.Tensor, torch.dtype], torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Return a NEW ``text_conditions`` dict with the connector applied (mirrors trainer.py:367-386).

    Upstream mutates ``batch["conditions"]`` in place; this returns a fresh dict instead, so a caller
    that keeps a reference to the cached tensors (a test, a retry) can never observe a half-converted
    batch. Everything the caller did not set is carried through untouched.

    Args:
        text_conditions: the batch's ``text_conditions`` — ``video_prompt_embeds`` +
            ``prompt_attention_mask``, and ``audio_prompt_embeds`` when the cache carries it (the
            LTX-2.5 hero cache does: ``[1024, 2048]``). A legacy cache carrying only ``prompt_embeds``
            is handled exactly as upstream does: the one tensor feeds BOTH modalities.
        create_embeddings: ``EmbeddingsProcessor.create_embeddings`` (or a CPU stub).
        device: where the connector's weights live. REQUIRED in practice on the Modal path and the
            reason this argument exists: signet's batches arrive on the CPU
            (``data/precomputed.py:333`` loads ``map_location="cpu"``; ``train/loop.py`` hands the
            raw DataLoader batch to the step), and it is the STRATEGY that does the
            ``.to(device, dtype)`` — which runs AFTER this. Upstream never meets that mismatch
            because its dataloader is ``Accelerator.prepare``d (``trainer.py:695``), so
            ``batch["conditions"]`` is already on device when ``_training_step`` reads it. Mirroring
            the call without that premise would put CPU tensors into CUDA connector weights and
            RuntimeError on step 1. ``None`` leaves the tensors where they are (the CPU tests and
            the dry-run, which are CPU/CPU end to end).
        to_additive_mask: override for the mask conversion; ``None`` uses the local mirror above. The
            mask is always built in ``video_features.dtype``, which is what upstream does
            (trainer.py:380).

    Returns:
        A dict with ``video_prompt_embeds`` / ``audio_prompt_embeds`` / ``prompt_attention_mask``
        replaced by the connector's OUTPUT (right-padded), everything else carried through.
    """
    out = dict(text_conditions)
    if "video_prompt_embeds" in out:
        video_features = out["video_prompt_embeds"]
        audio_features = out.get("audio_prompt_embeds")
    elif "prompt_embeds" in out:
        # Legacy single-tensor format — upstream duplicates it for both modalities (trainer.py:375).
        video_features = out["prompt_embeds"]
        audio_features = out["prompt_embeds"]
    else:
        raise KeyError(
            "[text_connector] text_conditions carries neither 'video_prompt_embeds' nor "
            f"'prompt_embeds' — got keys {sorted(out)}. The connector cannot be applied to a cache "
            "shape it does not recognise; re-run preprocess or leave training.apply_text_connector "
            "at its default False."
        )
    if "prompt_attention_mask" not in out:
        raise KeyError(
            "[text_connector] text_conditions carries no 'prompt_attention_mask'; "
            "create_embeddings needs it to build the additive mask (trainer.py:379-380)."
        )
    mask = out["prompt_attention_mask"]

    # Batch the un-batched: a bs=1 sample read straight off disk is [S, D] / [S]. The strategies
    # unsqueeze defensively themselves (ic_lora.py:306-309), but create_embeddings indexes
    # ``additive_mask[:, 0, 0, :]`` and MUST see a leading batch dim.
    if video_features.dim() == 2:
        video_features = video_features.unsqueeze(0)
    if audio_features is not None and audio_features.dim() == 2:
        audio_features = audio_features.unsqueeze(0)
    if mask.dim() == 1:
        mask = mask.unsqueeze(0)

    # Onto the connector's device BEFORE the forward — see the ``device`` arg's docstring. dtype is
    # deliberately left alone: the cache is already the checkpoint's dtype, and the strategy's own
    # ``.to(device, dtype)`` still runs afterwards on whatever comes back.
    if device is not None:
        video_features = video_features.to(device)
        if audio_features is not None:
            audio_features = audio_features.to(device)
        mask = mask.to(device)

    convert = to_additive_mask if to_additive_mask is not None else convert_to_additive_mask
    additive_mask = convert(mask, video_features.dtype)
    # DELIBERATE DEVIATION from upstream's bare call (trainer.py:381), numerically identical and
    # named rather than silent: the connector is FROZEN checkpoint weight and is never in the
    # optimizer, so any graph autograd builds through it is retained activation nothing will ever
    # call backward into. Running it grad-free keeps the loss value bit-identical to the bare call
    # AND preserves the invariant the pre-connector path already had — the tensors handed to the
    # strategy in ``text_conditions`` are leaf constants read off disk, not graph nodes. (House
    # discipline: the run-6/run-7 OOMs were both a missing no_grad around a text-side forward.)
    with torch.no_grad():
        video_embeds, audio_embeds, attention_mask = create_embeddings(
            video_features, audio_features, additive_mask
        )

    out["video_prompt_embeds"] = video_embeds
    if audio_embeds is not None:
        out["audio_prompt_embeds"] = audio_embeds
    out["prompt_attention_mask"] = attention_mask
    # The legacy key is consumed above; never leave a stale pre-connector copy behind it.
    out.pop("prompt_embeds", None)
    return out


# --------------------------------------------------------------------------------------------------
# The Modal-side builder — the REAL, FROZEN connector out of the checkpoint
# --------------------------------------------------------------------------------------------------


def build_text_connector(
    checkpoint_path: str,
    text_encoder_path: str | None,
    *,
    projections_path: str | None = None,
    device: str = "cuda",
    dtype: Any = None,
) -> tuple[CreateEmbeddings, Any]:
    """Load the frozen ``EmbeddingsProcessor`` and return ``(create_embeddings, processor)``.

    Mirrors upstream's own construction (trainer.py:424-434) and signet's existing OOM discipline:

      * built on ``device="cpu"`` FIRST, then ``.to(device)`` — ``SingleGPUModelBuilder``
        materializes the load on the TARGET device, and ``device="cuda"`` drags ~50 GB of the 44 GB
        checkpoint onto the GPU (signet's own run-6 OOM, fns.py:736-748).
      * ``feature_extractor = None`` afterwards (trainer.py:434) — the cache is already
        post-feature-extractor; the extractor's projections are dead weight on the train path.
      * the module is left RESIDENT: it is connector params only (~1-3 GB bf16), it is frozen
        checkpoint weight (never in the optimizer, never LoRA-wrapped), and it is needed EVERY step.

    Two upstream pins are in play and their signatures differ, so the parameter list is INSPECTED
    rather than assumed:

      * 2.3 pin d6053703: ``load_embeddings_processor(checkpoint_path, device, dtype)``
      * 2.5 pin v1.2.0:   ``load_embeddings_processor(checkpoint_path, gemma_model_path, device,
        dtype)``, where ``checkpoint_path`` is the WEIGHT FILES holding the embeddings-processor
        parameters and ``gemma_model_path`` is only read for the text encoder's hidden_size /
        num_hidden_layers when sizing the feature-extractor projections (model_loader.py:351-366).

    Where the projections live, and the two config shapes both supported here:

      * A 2.5 SPLIT pack keeps them in the PACKED text-encoder safetensors
        (``text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors``), NOT in the transformer,
        so the weights argument must be the PAIR ``(transformer, packed)``.
      * When ``model.text_encoder_id`` already names that packed file — the shape the live 2.5
        configs use — ``embedding_weight_paths(transformer, packed)`` derives the pair itself
        (``is_safetensors_file`` -> True, model_loader.py:107-108) and nothing else is needed.
      * When it names a Gemma ROOT DIRECTORY — the shape the shipped example config uses — upstream
        REFUSES to guess and raises (model_loader.py:109-114). ``projections_path``
        (``ltx25.text_encoder_projections_path``, resolved under WEIGHTS_DIR) supplies the packed
        file explicitly; ``gemma_model_path`` stays the root dir, which is exactly what upstream
        wants it for. The config layer refuses that combination with the flag on and no
        ``projections_path`` at CONFIG LOAD, so this never fails on a metered container.
      * A MONOLITH carries them with the transformer: ``embedding_weight_paths`` returns the single
        path and ``projections_path`` must stay None (also refused at config load).

    ``create_embeddings`` itself is byte-identical at both pins (embeddings_processor.py:69-94).
    """
    import inspect  # noqa: PLC0415

    import torch as _torch  # noqa: PLC0415
    from ltx_trainer.model_loader import load_embeddings_processor  # noqa: PLC0415

    if dtype is None:
        dtype = _torch.bfloat16

    params = inspect.signature(load_embeddings_processor).parameters
    if "gemma_model_path" in params:
        if text_encoder_path is None:
            raise RuntimeError(
                "[text_connector] this ltx-trainer pin's load_embeddings_processor requires "
                "gemma_model_path, but no text_encoder path was resolved. Set model.text_encoder_id "
                "to the Gemma-4 root directory or to the packed text-encoder .safetensors; on a "
                "SPLIT 2.5 pack whose text_encoder_id is the root directory, also set "
                "ltx25.text_encoder_projections_path to the packed file that carries the "
                "projections."
            )
        if projections_path is not None:
            # Explicit split-pack pair: the transformer holds no text projections, the packed
            # text-encoder file does. gemma_model_path stays whatever the config named, because
            # upstream reads it only for the encoder's hidden_size / num_hidden_layers.
            weight_paths: Any = (str(checkpoint_path), str(projections_path))
        else:
            from ltx_trainer.model_loader import embedding_weight_paths  # noqa: PLC0415

            # Derives the same pair when text_encoder_path IS the packed .safetensors, and returns
            # the transformer alone for a monolith. It RAISES for a split transformer + root dir —
            # a case the config layer already refused, so reaching it means the guard was bypassed.
            weight_paths = embedding_weight_paths(checkpoint_path, text_encoder_path)
        processor = load_embeddings_processor(
            checkpoint_path=weight_paths,
            gemma_model_path=text_encoder_path,
            device="cpu",
            dtype=dtype,
        )
    else:
        processor = load_embeddings_processor(
            checkpoint_path=checkpoint_path, device="cpu", dtype=dtype
        )
    # DROP THE FEATURE EXTRACTOR FIRST, then move (upstream does the reverse, trainer.py:431-434 —
    # it has no 44GB neighbour on the card). The cache is already post-extractor, so the extractor's
    # aggregate projections are dead weight; moving them onto a GPU that is already holding the 22B
    # transformer is a transit spike this arm cannot afford.
    processor.feature_extractor = None  # trainer.py:434 — the cache is already post-extractor.
    processor.to(device)
    # Frozen, explicitly. These weights are never trained and never enter the optimizer (signet's
    # build_optimizer walks the MODEL's parameters, and this module is not part of it), so marking
    # them here only stops autograd from retaining activations for a backward that will never come.
    # Pairs with the no_grad in apply_text_connector above; neither changes the loss value.
    processor.requires_grad_(False)
    processor.eval()
    return processor.create_embeddings, processor


def upstream_additive_mask() -> Callable[[torch.Tensor, torch.dtype], torch.Tensor]:
    """Return UPSTREAM's ``convert_to_additive_mask`` so the metered path uses ltx_core's own copy.

    Exported by both pins (``ltx_core.text_encoders.gemma.__init__``). Modal-side callers pass the
    result into ``apply_text_connector(..., to_additive_mask=...)`` so the local mirror above can
    never silently diverge from the version the connector was trained against.
    """
    from ltx_core.text_encoders.gemma import convert_to_additive_mask as _upstream  # noqa: PLC0415

    return _upstream


# --------------------------------------------------------------------------------------------------
# The CPU stub — dry-run / test only
# --------------------------------------------------------------------------------------------------


class CpuStubEmbeddingsProcessor:
    """A weightless stand-in for ``EmbeddingsProcessor`` with an IDENTITY connector.

    It reproduces upstream's LAYOUT behaviour exactly — ``_compute_right_pad_order`` /
    ``_apply_right_pad_order`` / ``_to_binary_mask`` (embeddings_processor.py:23-48) — and nothing
    else. That is deliberate: what this stub proves off-GPU is the PLUMBING and the left->right
    padding flip, which is the observable difference between a pre- and a post-connector batch. It
    proves NOTHING about the real connector's weights; only a GPU run does that.

    ``scale`` makes the stub's output distinguishable from its input so a step-level test can assert
    the strategy received the processor's OUTPUT rather than the raw cache.
    """

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale
        self.calls = 0

    @staticmethod
    def _right_pad_order(additive_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        binary = (additive_mask[:, 0, 0, :] >= 0).to(torch.int32)
        sort_idx = torch.argsort(binary, dim=-1, descending=True, stable=True)
        new_binary = torch.gather(binary, 1, sort_idx)
        new_additive = (new_binary.to(additive_mask.dtype) - 1) * torch.finfo(
            additive_mask.dtype
        ).max
        return sort_idx, new_additive[:, None, None, :]

    def create_embeddings(
        self,
        video_features: torch.Tensor,
        audio_features: torch.Tensor | None,
        additive_attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        self.calls += 1
        sort_idx, mask_for_connector = self._right_pad_order(additive_attention_mask)
        gathered = torch.gather(
            video_features, 1, sort_idx.unsqueeze(-1).expand_as(video_features)
        )
        binary = (mask_for_connector[:, 0, 0, :] >= 0).to(torch.int64)
        video_encoded = gathered * self.scale * binary.unsqueeze(-1).to(gathered.dtype)
        audio_encoded = None
        if audio_features is not None:
            audio_encoded = (
                torch.gather(
                    audio_features, 1, sort_idx.unsqueeze(-1).expand_as(audio_features)
                )
                * self.scale
            )
        return video_encoded, audio_encoded, binary
