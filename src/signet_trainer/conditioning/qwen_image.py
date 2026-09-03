"""conditioning.qwen_image — ``QwenImageStrategy``: base Qwen-Image (T2I) training (family #5).

⚠ STATUS: **UNVALIDATED-ON-WEIGHTS.** Every transform below is transcribed from cited sources
(ai-toolkit's ``qwen_image.py`` base arch — the stack that trained the Bruno prime on these exact
weights — and the qwen_edit family's own verified transcriptions), but no forward has run against
live weights through THIS code. The §7.4-style gate applies: the first live run must confirm the
primed behaviour at ~step 250 before anything is built on top. See the plan's risk register.

What this family is
-------------------
Base ``Qwen/Qwen-Image`` text-to-image. The SAME ``QwenImageTransformer2DModel`` as
Qwen-Image-Edit-2511 (60 blocks, hidden 3072 — METHOD §1: "identical target-module names and
shapes"), with the conditioning DELETED rather than changed:

* **No control slots, no reference prefix, no suffix.** The packed image stream is the target
  image alone; the loss covers the WHOLE image stream. The ``qwen_edit`` prefix/suffix slicing
  machinery (``qwen_edit.py`` DIVERGE #1) has no counterpart here — there is nothing to slice off.
* **Text encoding is TEXT-ONLY.** ai-toolkit's base arch goes as far as deleting the vision tower
  (``qwen_image.py:152`` — ``text_encoder.model.visual = None``). The prompt template and drop
  index differ from Edit's (base: the "Describe the image…" system prompt, ``drop_idx = 34``,
  ``tokenizer_max_length = 1024`` — diffusers ``pipeline_qwenimage.py``; Edit: the VL template at
  ``START_IDX = 64``, ``prep/qwen_edit_encode.py:265-287``). That distinction lives in the
  PREPROCESS arm; by the time a batch reaches this strategy the embeddings are computed, and this
  module consumes them identically.
* **The velocity target is the same**: ``noise - latents`` (ai-toolkit ``qwen_image.py:389-392``,
  ``get_loss_target`` — read directly from the BASE arch, not inherited from Edit).

Private-helper policy
---------------------
The tensor helpers below are **copies** of ``conditioning/qwen_edit.py``'s privates, cited
per-function. NOT imported: the house doctrine (``qwen_edit.py:390-393``) is that one family never
couples to another family's private helpers, so a refactor of one cannot silently change the
other. The copies are pinned equal by test (``tests/test_qwen_image_strategy.py`` feeds identical
payloads to both families' helpers and asserts identical outputs) — the ``H3_LORA_TARGET_REGEX``
precedent: duplication enforced by TEST, never by a cross-import.

The 2x2 pack is NOT copied — ``conditioning/qwen_edit_packing.qwen_edit_image_rows`` is the single
transcription of that transform (a checkpoint contract, ``qwen_edit_packing.py:113``) and is
PUBLIC precisely so it can be injected here as ``pack_fn``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch

# Shared arch constants — imported, never re-declared (qwen_edit.py:100-104 doctrine).
from signet_trainer.conditioning.qwen_edit_geometry import (
    QWEN_EDIT_LATENT_CHANNELS,
    QWEN_EDIT_PATCH,
    QWEN_EDIT_PATCH_DIM,
)
from signet_trainer.conditioning.qwen_image_geometry import QWEN_IMAGE_FRAMES
from signet_trainer.conditioning.strategy import Modality, ModelInputs, TrainingStrategy

__all__ = [
    "QWEN_IMAGE_DATA_SOURCES",
    "QWEN_IMAGE_TARGET_BATCH_KEYS",
    "QWEN_IMAGE_TEXT_BATCH_KEYS",
    "QwenImageModelInputs",
    "QwenImageStrategy",
]


# --------------------------------------------------------------------------------------------------
# Sources. TWO, not three — no control block. Family-prefixed for the qwen_edit.py:141-149 reason:
# a different VAE and a different text encoder produce tensors of the SAME rank as the LTX ones, so
# an unprefixed name could be paired with an LTX-encoded source and be silently wrong at the
# correct shape.
#
# ⚠ ``qwen_image_conditions`` carries text embeddings and NO ``"latents"`` key — it must NOT join
# ``data/precomputed.py``'s video-latent allowlist (the ``h3_conditions`` trap, qwen_edit.py:146).
# --------------------------------------------------------------------------------------------------

QWEN_IMAGE_DATA_SOURCES: tuple[str, ...] = (
    "qwen_image_latents",
    "qwen_image_conditions",
)

#: Batch keys per source, in lookup order — the mapped output key first, then the list-form
#: dir-name==output-key fallback (mirrors QWEN_EDIT_TARGET_BATCH_KEYS, qwen_edit.py:159-166).
QWEN_IMAGE_TARGET_BATCH_KEYS: tuple[str, ...] = (
    "qwen_image_latent_conditions",
    "qwen_image_latents",
)
QWEN_IMAGE_TEXT_BATCH_KEYS: tuple[str, ...] = (
    "qwen_image_text_conditions",
    "qwen_image_conditions",
)


# --------------------------------------------------------------------------------------------------
# The batch contract.
# --------------------------------------------------------------------------------------------------


@dataclass
class QwenImageModelInputs(ModelInputs):
    """``ModelInputs`` plus the Qwen wire format, T2I shape: one image block, no control fields.

    The wire is the SAME eight-kwarg call as qwen_edit (same transformer), with ``img_shapes``
    carrying exactly one ``(1, H2, W2)`` block:

        target_seq_len   packed rows of the target image — the ENTIRE image stream
        img_shapes       ``[[(1, H2, W2)]]`` — one block; RoPE is built inside the transformer
        txt_seq_lens     per-batch-item unpadded text length (mask sum)
        caption_dropped  whether the caption-dropout draw fired for this sample

    ``ref_seq_len`` stays ``None`` — this family has neither a prefix nor a suffix, so any consumer
    slicing on it would be wrong twice over.
    """

    target_seq_len: int = 0
    img_shapes: tuple[tuple[int, int, int], ...] = ()
    txt_seq_lens: tuple[int, ...] = ()
    caption_dropped: bool = False

    def transformer_kwargs(self) -> dict[str, Any]:
        """The exact ``QwenImageTransformer2DModel(**kwargs)`` call.

        Verbatim the qwen_edit wire (``qwen_edit.py:362-392`` — same transformer, same call):
        ``timestep`` is the already-normalized 0-1 sigma (the /1000 happened exactly once, in
        ``train/qwen_edit_step.py``'s draw); ``guidance=None`` is the value ai-toolkit passes.
        """
        return {
            "hidden_states": self.video.latent,
            "timestep": self.video.sigma,
            "guidance": None,
            "encoder_hidden_states": self.video.context,
            "encoder_hidden_states_mask": self.video.context_mask,
            "img_shapes": [[tuple(shape) for shape in self.img_shapes]],
            "txt_seq_lens": list(self.txt_seq_lens),
            "return_dict": False,
        }


# --------------------------------------------------------------------------------------------------
# Private tensor helpers — COPIES of conditioning/qwen_edit.py's, cited per-function and pinned
# equal by test. See the module docstring's private-helper policy.
# --------------------------------------------------------------------------------------------------


def _lookup(batch: Any, keys: Sequence[str], what: str, *, required: bool = True) -> Any:
    """First present key wins. Verbatim from ``qwen_edit.py:394-406``."""
    for key in keys:
        if key in batch:
            return batch[key]
    if not required:
        return None
    raise ValueError(
        f"batch is missing the {what} source: looked for {list(keys)}. The source dir -> output-key "
        f"wiring lives in modal/fns.py::_PRECOMPUTED_SOURCE_OUTPUT_KEYS and must cover every name "
        f"QwenImageStrategy.get_data_sources() declares — a source configured but not mapped "
        f"silently drops the whole sample from the index rather than raising."
    )


def _latent_grid(latent: torch.Tensor, name: str) -> tuple[int, int]:
    """Read ``(H_lat, W_lat)`` off a stored image latent. Verbatim from ``qwen_edit.py:409-457``
    (family name in messages updated); the F == 1 gate reads the shared constant."""
    if latent.ndim == 5:
        if latent.shape[0] != 1:
            raise ValueError(
                f"invalid {name}: leading batch dimension must be 1 (one sample per sequence), got "
                f"{latent.shape[0]} in {tuple(latent.shape)}."
            )
        latent = latent[0]
    if latent.ndim != 4:
        raise ValueError(
            f"invalid {name}: expected a [C, F, H, W] or [1, C, F, H, W] image latent, got "
            f"{latent.ndim}-D {tuple(latent.shape)}."
        )
    channels, frames, height, width = latent.shape
    if channels != QWEN_EDIT_LATENT_CHANNELS:
        raise ValueError(
            f"invalid {name}: leading dimension is {channels}, expected "
            f"{QWEN_EDIT_LATENT_CHANNELS} channels in [C, F, H, W] order. A [B, C, H, W] tensor "
            f"reaches here looking identical in RANK and would be read as C={channels}, "
            f"F={frames} — re-shape it to [C, F, H, W] rather than letting the frame gate below "
            f"report the wrong cause."
        )
    if frames != QWEN_IMAGE_FRAMES:
        raise ValueError(
            f"invalid {name}: F = {frames}, but qwen_image is an IMAGE family — every latent "
            f"carries exactly {QWEN_IMAGE_FRAMES} frame and img_shapes hardcodes it "
            f"(qwen_image_edit_plus.py:236 builds (1, h//2, w//2); the base arch shares the "
            f"transform). A multi-frame latent would pack into rows that the transformer's RoPE "
            f"prices as a single frame."
        )
    if height % QWEN_EDIT_PATCH or width % QWEN_EDIT_PATCH:
        raise ValueError(
            f"invalid {name}: latent grid {height}x{width} is not divisible by the 2x2 pack "
            f"(qwen_image_edit_plus.py:223-229). Pixel dims must be a multiple of 16 "
            f"(VAE scale 8 x pack 2)."
        )
    return int(height), int(width)


def _rows_and_grid(
    payload: Any,
    name: str,
    pack_fn: Callable[[torch.Tensor], torch.Tensor] | None,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Coerce a payload to ``([1, rows, 64], (H2, W2))``. Verbatim from ``qwen_edit.py:461-556``
    (construction hint in the pack_fn refusal updated to name this family's strategy)."""
    grid: tuple[int, int] | None = None
    tensor: Any = payload
    if isinstance(payload, dict):
        for key in ("latents", "rows", "hidden_states"):
            if payload.get(key) is not None:
                tensor = payload[key]
                break
        else:
            raise ValueError(
                f"invalid {name} payload: no 'latents'/'rows'/'hidden_states' tensor in "
                f"{sorted(payload)}."
            )
        declared = payload.get("latent_hw")
        if declared is not None:
            grid = (int(declared[0]), int(declared[1]))
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"invalid {name}: expected a torch.Tensor, got {type(tensor).__name__}.")

    if tensor.ndim >= 4:
        latent_h, latent_w = _latent_grid(tensor, name)
        if pack_fn is None:
            raise ValueError(
                f"invalid {name}: got a {tensor.ndim}-D {tuple(tensor.shape)} latent, but the "
                f"packed sequence consumes ROW-MAJOR [1, rows, {QWEN_EDIT_PATCH_DIM}] tensors. The "
                f"2x2 pack (view/permute/reshape, qwen_image_edit_plus.py:223-229) is NOT applied "
                f"because no pack_fn was injected: the intra-patch element ORDER is a checkpoint "
                f"contract and a wrong order corrupts training silently at the correct shape. "
                f"Construct the strategy with "
                f"QwenImageStrategy(..., pack_fn=conditioning.qwen_edit_packing.qwen_edit_image_rows)"
                f" — the single transcription of that transform — or pack upstream."
            )
        rows = pack_fn(tensor)
        expected_grid = (latent_h // QWEN_EDIT_PATCH, latent_w // QWEN_EDIT_PATCH)
    else:
        if grid is None:
            raise ValueError(
                f"invalid {name}: rows-form input {tuple(tensor.shape)} has already been packed and "
                f"no longer carries its latent grid, but img_shapes needs (F, H//2, W//2) per block "
                f"(qwen_image_edit_plus.py:236,305). Declare it as payload['latent_hw'] = "
                f"(H_lat, W_lat) — the LATENT grid, never the pixel size: reconstructing latent "
                f"dims from pixel metadata is Pitfall 2, the 166.9 GiB OOM."
            )
        rows = tensor
        expected_grid = (grid[0] // QWEN_EDIT_PATCH, grid[1] // QWEN_EDIT_PATCH)

    if rows.ndim == 2:
        rows = rows.unsqueeze(0)
    if rows.ndim != 3:
        raise ValueError(
            f"invalid {name}: expected [1, rows, {QWEN_EDIT_PATCH_DIM}] or "
            f"[rows, {QWEN_EDIT_PATCH_DIM}] after packing, got {rows.ndim}-D {tuple(rows.shape)}."
        )
    if rows.shape[0] != 1:
        raise ValueError(
            f"invalid {name}: leading batch dimension must be 1 (one sample per sequence), got "
            f"{rows.shape[0]} in {tuple(rows.shape)}."
        )
    if rows.shape[2] != QWEN_EDIT_PATCH_DIM:
        raise ValueError(
            f"invalid {name}: packed row width is {rows.shape[2]}, expected "
            f"{QWEN_EDIT_PATCH_DIM} (= {QWEN_EDIT_LATENT_CHANNELS} channels x "
            f"{QWEN_EDIT_PATCH}x{QWEN_EDIT_PATCH} pack). This is img_in's input width; a different "
            f"one is a different checkpoint."
        )
    if rows.shape[1] != expected_grid[0] * expected_grid[1]:
        raise ValueError(
            f"invalid {name}: {rows.shape[1]} packed row(s) but the declared/derived latent grid "
            f"{expected_grid[0]}x{expected_grid[1]} prices "
            f"{expected_grid[0] * expected_grid[1]}. img_shapes and the row block would then "
            f"describe different images to the same RoPE clock."
        )
    return rows, expected_grid


def _text_payload(payload: Any, name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Read ``(embeds, mask)`` out of a text payload. Verbatim from ``qwen_edit.py:559-609``.
    The mask stays INTEGER (DIVERGE #2 there): txt_seq_lens is its SUM, and an additive ``-inf``
    mask sums to ``-inf``."""
    if isinstance(payload, dict):
        embeds = None
        for key in ("prompt_embeds", "encoder_hidden_states", "embeddings", "text_embeds"):
            if payload.get(key) is not None:
                embeds = payload[key]
                break
        if embeds is None:
            raise ValueError(
                f"invalid {name} payload: no 'prompt_embeds'/'encoder_hidden_states'/'embeddings'/"
                f"'text_embeds' tensor in {sorted(payload)}."
            )
        mask = None
        for key in ("prompt_embeds_mask", "encoder_hidden_states_mask", "attention_mask"):
            if payload.get(key) is not None:
                mask = payload[key]
                break
    else:
        raise TypeError(
            f"invalid {name} payload: expected a dict carrying the text-encoder embeddings and "
            f"their mask, got {type(payload).__name__}. The mask is not optional — txt_seq_lens is "
            f"derived from it (qwen_image_edit_plus.py:329) and a padded-length fallback would "
            f"attend to pad tokens."
        )
    if not isinstance(embeds, torch.Tensor):
        raise TypeError(f"invalid {name}: embeddings must be a torch.Tensor.")
    if mask is None:
        raise ValueError(
            f"invalid {name} payload: no 'prompt_embeds_mask'/'encoder_hidden_states_mask'/"
            f"'attention_mask'. txt_seq_lens = mask.sum(dim=1) (qwen_image_edit_plus.py:329), so "
            f"without the mask the model attends over the PADDED length — which for a short "
            f"caption is mostly pad tokens, silently."
        )
    if embeds.ndim == 2:
        embeds = embeds.unsqueeze(0)
    if mask.ndim == 1:
        mask = mask.unsqueeze(0)
    if embeds.ndim != 3 or mask.ndim != 2:
        raise ValueError(
            f"invalid {name}: expected embeddings [1, n_text, dim] and mask [1, n_text], got "
            f"{tuple(embeds.shape)} and {tuple(mask.shape)}."
        )
    if embeds.shape[1] != mask.shape[1]:
        raise ValueError(
            f"invalid {name}: embeddings carry {embeds.shape[1]} text token(s) but the mask covers "
            f"{mask.shape[1]}. txt_seq_lens is derived from the MASK, so the mismatch would price "
            f"a text stream of one length and attend over another."
        )
    return embeds, mask.to(torch.int64)


def _unwrap_model_output(model_output: Any) -> torch.Tensor:
    """Verbatim from ``qwen_edit.py:612-626`` — the ``return_dict=False`` / ``[0]`` contract."""
    if isinstance(model_output, torch.Tensor):
        return model_output
    if isinstance(model_output, Sequence) and len(model_output) >= 1:
        first = model_output[0]
        if isinstance(first, torch.Tensor):
            return first
    sample = getattr(model_output, "sample", None)
    if isinstance(sample, torch.Tensor):
        return sample
    raise TypeError(
        f"invalid model_output: expected a tensor, a (sample, ...) sequence (the return_dict=False "
        f"form ai-toolkit indexes at qwen_image_edit_plus.py:344), or an object with a .sample "
        f"tensor; got {type(model_output).__name__}."
    )


def _masked_velocity_loss(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Verbatim from ``qwen_edit.py:629-635`` (itself citing ``ic_lora.py:289-291``)."""
    loss = (prediction.float() - target.float()).pow(2)
    m = mask.unsqueeze(-1).float()
    return loss.mul(m).mean(dim=[-2, -1]) / m.mean(dim=[-2, -1]).clamp(min=1e-8)


# --------------------------------------------------------------------------------------------------
# The strategy — dataloader batch -> packed T2I sequence, loss over the whole image stream.
# --------------------------------------------------------------------------------------------------


class QwenImageStrategy(TrainingStrategy):
    """Base Qwen-Image T2I training strategy (family #5). ⚠ UNVALIDATED-ON-WEIGHTS — see module
    docstring.

    The qwen_edit strategy with the conditioning deleted: no ``control_slots``, no
    ``blank_slot_fill``, no ``blank_latent_fn`` — a T2I sample is
    ``(target latent, text conditioning)`` and nothing else.
    """

    def __init__(
        self,
        *,
        caption_dropout_rate: float = 0.0,
        pack_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        sigma_fn: Callable[[int], Any] | None = None,
        empty_text_conditions: Any = None,
        max_packed_rows: int | None = None,
        device: Any = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        if not 0.0 <= caption_dropout_rate <= 1.0:
            raise ValueError(
                f"invalid caption_dropout_rate {caption_dropout_rate}: expected 0.0..1.0."
            )
        self.caption_dropout_rate = caption_dropout_rate
        self.pack_fn = pack_fn
        self.sigma_fn = sigma_fn
        self.empty_text_conditions = empty_text_conditions
        self.max_packed_rows = max_packed_rows
        self.device = device
        self.dtype = dtype

    def get_data_sources(self) -> Sequence[Any]:
        """The TWO qwen_image precomputed sources — the LTX siblings' ``["latents", "conditions"]``
        shape, family-prefixed. One fewer than qwen_edit: no control block."""
        return list(QWEN_IMAGE_DATA_SOURCES)

    def _resolve_sigma(self, batch: Any, batch_size: int) -> torch.Tensor:
        """Verbatim from ``qwen_edit.py:734-763`` — never defaulted, because ``sigma = 0`` is CLEAN
        on Qwen's noise-ward clock and would train every step against an unnoised target."""
        for key in ("sigma", "sigmas", "t"):
            if key in batch and batch[key] is not None:
                sigma = batch[key]
                break
        else:
            if self.sigma_fn is None:
                raise ValueError(
                    "batch carries no 'sigma' and no sigma_fn was injected. The qwen_image "
                    "timestep distribution is the trainer's decision (ai-toolkit trains this "
                    "family under the bsmntw bell curve, NOT a uniform draw), so it is supplied "
                    "rather than assumed here — and it is never defaulted, because sigma = 0 is "
                    "CLEAN on Qwen's noise-ward clock and would train every step against an "
                    "unnoised target."
                )
            sigma = self.sigma_fn(batch_size)
        sigma = torch.as_tensor(sigma, device=self.device, dtype=self.dtype).reshape(-1)
        if sigma.numel() != batch_size:
            raise ValueError(
                f"sigma has {sigma.numel()} element(s) for batch size {batch_size}: Qwen takes one "
                f"scalar timestep PER BATCH ITEM (qwen_image_edit_plus.py:336), not per token."
            )
        return sigma

    def _text(
        self, batch: Any, batch_size: int, generator: torch.Generator | None
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Verbatim from ``qwen_edit.py:803-843`` — dropout SWAPS for the encoded empty caption,
        never zeroes (zero is not the unconditional embedding of any text encoder)."""
        payload = _lookup(batch, QWEN_IMAGE_TEXT_BATCH_KEYS, "text condition")
        dropped = False
        if self.caption_dropout_rate > 0.0:
            # The draw must live on the GENERATOR's device: torch.rand(1, generator=g) allocates on
            # CPU, and the training step hands in a CUDA-bound generator (qwen_image_step.py:117-125),
            # which raises "Expected a 'cpu' device type for generator but found 'cuda'" at step 1 —
            # after the full weight load, x11 retries. Reproduced 2026-09-03. The tests never saw it
            # because they pin device="cpu" and pass generator=None. Same form as the latent noise
            # draw below (torch.randn(..., device=..., generator=...)).
            draw_device = generator.device if generator is not None else "cpu"
            draw = torch.rand(1, generator=generator, device=draw_device).item()
            dropped = draw < self.caption_dropout_rate
            if dropped:
                empty = batch.get("empty_text_conditions", self.empty_text_conditions)
                if empty is None:
                    raise ValueError(
                        f"caption_dropout_rate={self.caption_dropout_rate} fired for this sample "
                        f"but no empty-caption conditioning is available (batch key "
                        f"'empty_text_conditions', or the empty_text_conditions constructor "
                        f"argument). Dropout SWAPS the caption for the encoded empty string; it "
                        f"does not zero the embeddings, because zero is not the unconditional "
                        f"embedding of any text encoder and the sampler never visits it."
                    )
                payload = empty
        embeds, mask = _text_payload(payload, "text conditions")
        embeds = embeds.to(self.device, dtype=self.dtype)
        mask = mask.to(self.device)
        if embeds.shape[0] != batch_size:
            raise ValueError(
                f"text conditioning carries {embeds.shape[0]} item(s) but the latent batch is "
                f"{batch_size}."
            )
        return embeds, mask, dropped

    def prepare_training_inputs(
        self, batch: Any, *, generator: torch.Generator | None = None
    ) -> QwenImageModelInputs:
        """Turn one qwen_image sample into the packed T2I sequence.

        The qwen_edit assembly (``qwen_edit.py:845-972``) with steps 3-4 (control resolution and
        concatenation) DELETED:

          1. pack the target latent -> ``[1, n_target, 64]``; ``img_shapes`` is its single
             ``(1, H2, W2)`` block;
          2. noise at the sampled sigma, noise-ward, velocity target ``eps - x0``
             (ai-toolkit ``qwen_image.py:389-392`` — the BASE arch's own ``get_loss_target``);
          3. loss mask ``True`` over the ENTIRE image stream — there is no conditioning block to
             exclude.
        """
        target_payload = _lookup(batch, QWEN_IMAGE_TARGET_BATCH_KEYS, "target image latent")
        target_rows, target_grid = _rows_and_grid(target_payload, "target latents", self.pack_fn)
        target_rows = target_rows.to(self.device, dtype=self.dtype)
        batch_size, target_seq_len, _ = target_rows.shape

        # ── (2) noise at the sampled sigma. Noise-ward: sigma = 0 is CLEAN. ───────────────────────
        sigma = self._resolve_sigma(batch, batch_size)
        noise = batch.get("noise")
        noise = (
            torch.as_tensor(noise, device=self.device, dtype=self.dtype)
            if noise is not None
            else torch.randn(
                target_rows.shape, dtype=self.dtype, device=self.device, generator=generator
            )
        )
        if noise.shape != target_rows.shape:
            raise ValueError(
                f"supplied noise {tuple(noise.shape)} does not match the packed target "
                f"{tuple(target_rows.shape)}."
            )
        sigma_expanded = sigma.view(-1, 1, 1)
        noisy_target = (1.0 - sigma_expanded) * target_rows + sigma_expanded * noise
        # NOISE-ward velocity, read from the BASE arch itself: ai-toolkit qwen_image.py:389-392
        # returns (noise - batch.latents).
        video_targets = noise - target_rows

        if self.max_packed_rows and target_seq_len > self.max_packed_rows:
            raise ValueError(
                f"packed sequence is {target_seq_len} row(s), over the {self.max_packed_rows}-row "
                f"ceiling. A T2I sample has no control block to trim — the levers are the training "
                f"resolution and the ceiling itself."
            )

        embeds, mask, caption_dropped = self._text(batch, batch_size, generator)

        # ── (3) loss mask: True over the WHOLE image stream. No suffix, no prefix. ────────────────
        video_loss_mask = torch.ones(
            batch_size, target_seq_len, dtype=torch.bool, device=self.device
        )

        img_shapes = ((1, target_grid[0], target_grid[1]),)

        video_modality = Modality(
            enabled=True,
            latent=noisy_target,
            sigma=sigma,
            # One scalar per batch item (qwen_image_edit_plus.py:336); broadcast view for the
            # shared contract — the AUTHORITATIVE value is ``sigma``.
            timesteps=sigma.view(-1, 1).expand(-1, target_seq_len),
            # Qwen builds RoPE INSIDE the transformer from img_shapes + txt_seq_lens; this is a
            # tensor VIEW of the single block, for contract compatibility only.
            positions=torch.tensor(img_shapes, dtype=torch.int64, device=self.device).unsqueeze(0),
            context=embeds,
            # INT 0/1, never additive -inf — txt_seq_lens is its SUM.
            context_mask=mask,
        )

        return QwenImageModelInputs(
            video=video_modality,
            audio=None,
            video_targets=video_targets,
            audio_targets=None,
            video_loss_mask=video_loss_mask,
            audio_loss_mask=None,
            ref_seq_len=None,  # neither a prefix nor a suffix exists on this family
            target_seq_len=target_seq_len,
            img_shapes=img_shapes,
            txt_seq_lens=tuple(int(n) for n in mask.sum(dim=1).tolist()),
            caption_dropped=caption_dropped,
        )

    def compute_loss(self, model_inputs: ModelInputs, model_output: Any) -> torch.Tensor:
        """Masked velocity loss over the WHOLE image stream — exactly ONE legal output length.

        qwen_edit's guard admits two lengths (full packed sequence OR read-back target prefix,
        ``qwen_edit.py:974-1032``) because its sequence has a control suffix. A T2I sequence is the
        target alone, so the two collapse to one and anything else is refused — including an output
        LONGER than the target, which on this family can only mean the model was fed a sequence
        this strategy did not build.
        """
        target_seq_len = getattr(model_inputs, "target_seq_len", None)
        if not target_seq_len:
            raise ValueError(
                "compute_loss needs QwenImageModelInputs.target_seq_len to size the loss. A plain "
                "ModelInputs cannot carry it, and ref_seq_len is deliberately None for this family."
            )
        prediction = _unwrap_model_output(model_output)
        if prediction.ndim != 3:
            raise ValueError(
                f"invalid model_output: expected [B, rows, {QWEN_EDIT_PATCH_DIM}], got "
                f"{prediction.ndim}-D {tuple(prediction.shape)}."
            )
        if prediction.shape[1] != target_seq_len:
            raise ValueError(
                f"model_output carries {prediction.shape[1]} row(s) but the T2I image stream is "
                f"{target_seq_len}. This family packs NO control block, so there is exactly one "
                f"legal output length — a longer output means the model was fed a sequence this "
                f"strategy did not build, and slicing it here would silently train against "
                f"misaligned rows."
            )
        return _masked_velocity_loss(
            prediction, model_inputs.video_targets, model_inputs.video_loss_mask
        ).mean()
