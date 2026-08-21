"""``WanStrategy`` — the native Wan 2.1 t2v flow-matching objective (family ``wan``, engine ``native``).

TRANSCRIPTION SOURCE — kohya-ss/musubi-tuner @ ``8934cfb``, the EXACT pin the signet wan oracle
(``wan_reference/wan21_kaboom.safetensors``) trained under; the full spec with file:line cites
lives at ``notes/WAN_NATIVE_SPEC.md`` (signet-work). The three facts that shape this module:

* **The oracle trained on the SIGMA path, shift-free.** ``ss_timestep_sampling = sigma`` in the
  oracle's own metadata: sigma is UNIFORM on the 1/1000 grid and ``discrete_flow_shift`` never
  acts (musubi's training scheduler never calls ``set_timesteps``; the shift lives only in
  inference sampling — ``scheduling_flow_match_discrete.py:79-86,145``). The step builder in
  ``train/wan_step.py`` draws accordingly; there is NO shift parameter anywhere on this path,
  deliberately.
* **Noise-ward convention** (``t=1`` is pure noise): ``noisy = sigma * noise + (1 - sigma) *
  latents`` and the velocity target is ``noise - latents`` (``wan_train_network.py:714``,
  ``trainer_base.py:748``). Note the SIGN — the reverse of a latents-ward flow convention; a
  flipped target trains a model that runs the ODE backwards at a perfectly ordinary loss.
* **Text rides unmasked, zero-padded to 512.** musubi caches umT5 states UNPADDED per prompt and
  re-pads with ZEROS to ``text_len=512`` at model time with ``context_lens=None`` — cross
  attention runs over the pads (``wan/modules/model.py:872-875``). The diffusers
  ``WanTransformer3DModel`` takes already-padded ``encoder_hidden_states`` and runs the same
  unmasked cross attention, so zero-padding here IS the parity move, not an approximation.

BACKEND: the diffusers ``WanTransformer3DModel`` forward
(``hidden_states, timestep, encoder_hidden_states``), NOT a vendored copy of musubi's
``WanModel``. Measured on the class (tiny-config instantiation, this repo, 2026-08-21): each
``blocks.N`` carries EXACTLY 10 ``nn.Linear`` — ``attn1/attn2 x {to_q,to_k,to_v,to_out.0}`` +
``ffn.net.0.proj`` + ``ffn.net.2`` — mapping 1:1 onto musubi's 10 targeted Linears per
``WanAttentionBlock`` (self_attn/cross_attn q,k,v,o + ffn.0 + ffn.2), so the 14B model's 40
blocks give the SAME 400 adapted modules the oracle artifact carries (1200 tensors). The
acceptance gate for the backend choice is the oracle loss-curve reproduction on the Kaboom cache
— METERED, dispatched only on Timothy's word.

Import tier: CONFINED + torch. No diffusers import at module scope — the strategy takes the
loaded transformer per call, so this module stays importable and testable without weights.
"""

from __future__ import annotations

from typing import Any

import torch

__all__ = [
    "WAN_LORA_TARGET_REGEX",
    "WAN_TEXT_DIM",
    "WAN_TEXT_LEN",
    "WanStrategy",
]

#: umT5-xxl encoder width — the ragged per-prompt cache is ``[L, 4096]`` (musubi ``t5.py:512-514``).
WAN_TEXT_DIM: int = 4096

#: The fixed text sequence length the DiT re-pads to (``wan/configs/shared_config.py`` text_len).
WAN_TEXT_LEN: int = 512

#: The PEFT ``target_modules`` regex for the native wan LoRA — the 10 per-block Linears measured
#: on ``WanTransformer3DModel`` (module docstring), and NOTHING outside ``blocks.`` (musubi's own
#: exclusion regex drops patch/text/time embedders, norms and the head — ``lora_wan.py:36-37``).
#: 40 blocks x 10 = 400 modules on t2v-14B, the oracle artifact's own count.
WAN_LORA_TARGET_REGEX: str = (
    r"blocks\.\d+\.(attn1|attn2)\.(to_q|to_k|to_v|to_out\.0)"
    r"|blocks\.\d+\.ffn\.net\.(0\.proj|2)"
)


class WanStrategy:
    """Noising, text padding and loss for one native wan training step (batch size 1, bucket law).

    Stateless apart from device/dtype; every method takes explicit tensors so tests drive it with
    tiny shapes on CPU. The per-sample cache contract it reads (written by ``prep/wan_encode.py``):

    * ``latent_conditions["latents"]`` — ``[16, F_lat, H_lat, W_lat]``, ALREADY per-channel
      normalized (``(mu - mean) / std``, the 16-channel constants from ``vae.py:663-698``); train
      applies NO further scaling (musubi's ``scale_shift_latents`` is identity,
      ``wan_train_network.py:528``).
    * ``text_conditions["t5_embeds"]`` — ragged ``[L, 4096]``, L <= 512, unpadded.
    """

    def __init__(self, *, device: Any, dtype: torch.dtype = torch.bfloat16) -> None:
        self.device = device
        self.dtype = dtype

    # ------------------------------------------------------------------ text

    def pad_text(self, t5_embeds: torch.Tensor) -> torch.Tensor:
        """Zero-pad a ragged ``[L, 4096]`` cache entry to ``[1, 512, 4096]`` (see module doc)."""
        if t5_embeds.ndim != 2 or t5_embeds.shape[-1] != WAN_TEXT_DIM:
            raise ValueError(
                f"t5_embeds must be [L, {WAN_TEXT_DIM}], got {tuple(t5_embeds.shape)} — the cache "
                f"is UNPADDED per prompt (musubi's varlen contract); a pre-padded or transposed "
                f"payload here would double-pad or matmul-fail deep in cross attention."
            )
        length = t5_embeds.shape[0]
        if length > WAN_TEXT_LEN:
            raise ValueError(
                f"t5_embeds carries {length} tokens > text_len {WAN_TEXT_LEN} — the tokenizer "
                f"truncates at {WAN_TEXT_LEN}, so an over-length cache entry was not produced by "
                f"the wan encode pass."
            )
        padded = t5_embeds.new_zeros((WAN_TEXT_LEN, WAN_TEXT_DIM))
        padded[:length] = t5_embeds
        return padded.unsqueeze(0)

    # ------------------------------------------------------------------ noising + target

    def prepare_training_inputs(
        self, latents: torch.Tensor, sigma: torch.Tensor, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(noisy_latents[1,C,F,H,W], target[1,C,F,H,W] fp32, noise)`` for one sample.

        ``noisy = sigma * noise + (1 - sigma) * latents`` — noise-ward (``trainer_base.py:748``);
        ``target = noise - latents`` in fp32 (``wan_train_network.py:714``: latents are cast fp32
        before the subtraction; the bf16 noise upcasts in the arithmetic).
        """
        if latents.ndim != 4:
            raise ValueError(
                f"latents must be [C, F, H, W] (bucket law: batch size 1, unwrapped), got "
                f"{tuple(latents.shape)}."
            )
        noise = torch.randn(
            latents.shape, generator=generator, device=latents.device, dtype=latents.dtype
        )
        sigma = sigma.to(device=latents.device, dtype=torch.float32)
        noisy = sigma * noise.float() + (1.0 - sigma) * latents.float()
        target = noise.float() - latents.float()
        return noisy.to(self.dtype).unsqueeze(0), target.unsqueeze(0), noise

    # ------------------------------------------------------------------ loss

    def loss(self, model_pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Plain MSE over the WHOLE tensor — no masking, no per-timestep weighting.

        musubi: ``weighting_scheme="none"`` -> weight None; ``F.mse_loss(pred, target,
        reduction="none").mean()`` (``trainer_base.py:1202-1206``). The pred/target are
        unpatchified ``[B, 16, F, H, W]``, so padding never reaches the loss.
        """
        if model_pred.shape != target.shape:
            raise ValueError(
                f"pred {tuple(model_pred.shape)} vs target {tuple(target.shape)} — an "
                f"unpatchify/shape mismatch would broadcast into a plausible wrong loss."
            )
        return torch.nn.functional.mse_loss(
            model_pred.float(), target.float(), reduction="none"
        ).mean()
