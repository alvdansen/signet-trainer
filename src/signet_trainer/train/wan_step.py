"""``build_wan_step_fn`` — the native wan per-step forward for ``train/loop.py``'s ``step_fn`` seam.

The oracle-parity contract (``conditioning/wan.py``'s module doc carries the provenance; the full
transcription is ``notes/WAN_NATIVE_SPEC.md``):

* **Sigma draw: UNIFORM on the 1/1000 grid, SHIFT-FREE.** The oracle's own metadata says
  ``ss_timestep_sampling = sigma`` — musubi's default path, where ``discrete_flow_shift`` never
  acts (the training scheduler's ``set_timesteps`` is never called). The draw transcribed from
  ``trainer_base.py:729-748``: index ``i ~ U{0..999}`` over ``sigmas = linspace(1, 0, 1001)[:-1]``
  gives ``sigma = 1 - i/1000`` in ``{1.0 … 0.001}``; ``model_t = 1000 * sigma`` EXACTLY (no ``+1``
  — that belongs to the OTHER branch). There is deliberately NO shift parameter in this module.
* **No per-timestep loss weighting** (``weighting_scheme="none"`` -> ``None``).
* **bf16 autocast around the DiT forward** with the adapter's trainable params outside it — the
  musubi precision recipe (``trainer_base.py:1701-1702`` pins network_dtype fp32;
  ``wan_train_network.py:709`` wraps the call in ``accelerator.autocast()``).

Seam signature (identical to the qwen builders)::

    step_fn(model, batch, schedule, rng, *, device, dtype) -> loss   (0-dim float32 scalar)

``schedule`` and ``rng`` stay deliberately unused: the wan draw is the discrete uniform grid
above, not the LTX shifted-logit-normal, and the noise stream is owned by a seeded
``torch.Generator`` (the loop's numpy Generator cannot feed ``torch.randn``) — the same recorded
divergence as ``qwen_edit_step.py:527-534``.
"""

from __future__ import annotations

from typing import Any, Callable

import torch

from signet_trainer.conditioning.wan import WanStrategy

__all__ = [
    "WAN_NUM_TRAIN_TIMESTEPS",
    "build_wan_step_fn",
    "wan_collate_fn",
]

#: musubi ``FlowMatchDiscreteScheduler(num_train_timesteps=1000)`` — the grid size of the draw.
WAN_NUM_TRAIN_TIMESTEPS: int = 1000


def wan_collate_fn(batch: Any) -> Any:
    """bs=1 is LOCKED (single-bucket law): unwrap, never restructure — the ragged ``t5_embeds``
    payload must reach the strategy exactly as the cache wrote it."""
    return batch[0]


def build_wan_step_fn(
    strategy: WanStrategy,
    *,
    seed: int,
    transformer_dtype: torch.dtype = torch.bfloat16,
) -> Callable[..., torch.Tensor]:
    """Build the native wan ``step_fn``. ``strategy`` carries device/dtype; ``seed`` owns the
    noise + sigma stream (ONE generator for both, so a run is reproducible from its seed)."""
    if strategy is None:
        raise ValueError(
            "build_wan_step_fn requires an already-constructed WanStrategy — it carries "
            "device/dtype so this module stays importable and testable without weights."
        )

    state: dict[str, Any] = {"generator": None, "device": None, "steps": 0}

    def _generator(device: Any) -> torch.Generator:
        if state["generator"] is None:
            generator = torch.Generator(device=device)
            generator.manual_seed(int(seed))
            state["generator"] = generator
            state["device"] = str(device)
            return generator
        if str(device) != state["device"]:
            raise RuntimeError(
                f"the training device changed mid-run ({state['device']} -> {device}): a "
                f"torch.Generator is device-bound at construction; continuing would silently "
                f"re-seed the noise stream."
            )
        return state["generator"]

    def _wan_step(
        model: Any,
        batch: dict[str, Any],
        schedule_: Any,
        rng_: Any,
        *,
        device: Any,
        dtype: Any,
    ) -> torch.Tensor:
        del schedule_, rng_, dtype  # recorded divergences — see module doc
        state["steps"] += 1
        generator = _generator(device)

        latent_payload = batch["latent_conditions"]
        latents = (
            latent_payload["latents"] if isinstance(latent_payload, dict) else latent_payload
        )
        text_payload = batch["text_conditions"]
        t5_embeds = text_payload["t5_embeds"] if isinstance(text_payload, dict) else text_payload
        latents = latents.to(device)
        t5_embeds = t5_embeds.to(device)

        # THE DRAW — uniform grid index, sigma = 1 - i/1000, model_t = 1000*sigma (no +1).
        index = torch.randint(
            0, WAN_NUM_TRAIN_TIMESTEPS, (1,), generator=generator, device=device
        )
        sigma = 1.0 - index.float() / WAN_NUM_TRAIN_TIMESTEPS
        timestep = sigma * WAN_NUM_TRAIN_TIMESTEPS

        noisy, target, _ = strategy.prepare_training_inputs(latents, sigma, generator)
        encoder_hidden_states = strategy.pad_text(t5_embeds).to(transformer_dtype)

        with torch.autocast(
            device_type=torch.device(device).type,  # accepts str and torch.device alike
            dtype=transformer_dtype,
            enabled=True,
        ):
            model_pred = model(
                hidden_states=noisy,
                timestep=timestep,
                encoder_hidden_states=encoder_hidden_states,
                return_dict=False,
            )[0]

        return strategy.loss(model_pred, target)

    return _wan_step
