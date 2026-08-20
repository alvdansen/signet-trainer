"""train.qwen_image_step — the base Qwen-Image (T2I) per-step forward for ``train_loop``'s seam.

⚠ STATUS: **UNVALIDATED-ON-WEIGHTS** — same gate as ``conditioning/qwen_image.py``.

The timestep machinery is IMPORTED from ``train/qwen_edit_step.py``, not copied
-------------------------------------------------------------------------------
``qwen_edit_timestep_draw`` / ``_grid`` / ``_weights`` are PUBLIC (in that module's ``__all__``)
and **arch-independent**: the grid is ``linspace(1000, 1, 1000)`` and ``sigma = t / 1000``
(``qwen_edit_step.py:191-211``, transcribed from ``custom_flowmatch_sampler.py:116-117``) — no
flow-shift enters the TRAINING draw on either qwen arch. The METHOD §8 shift values (Edit 3.0,
base 7.0) are a *sampling-time* scheduler concept; the training distribution both archs ran under
in ai-toolkit is the same discrete-uniform draw with the same bsmntw bell-curve weights (the Bruno
prime — base Qwen-Image, ``timestep_type: weighted``, flowmatch — trained through exactly this
sampler). So this family imports the draw rather than re-transcribing it: one home, and a fix
lands in both families at once.

What IS family-local here: the collate (identity, batch locked at 1) and the step closure that
wires the draw to ``QwenImageStrategy`` — whose loss covers the WHOLE image stream (no control
suffix to slice, unlike ``_qwen_edit_step``'s step 6).
"""

from __future__ import annotations

from typing import Any, Callable, MutableSequence

import torch

from signet_trainer.conditioning.qwen_edit_geometry import QWEN_EDIT_PATCH_DIM
from signet_trainer.train.qwen_edit_step import (
    QWEN_EDIT_MAX_TIMESTEP_INDEX,
    QWEN_EDIT_MIN_TIMESTEP_INDEX,
    QWEN_EDIT_NUM_TRAIN_TIMESTEPS,
    QwenEditTimestepDraw,
    qwen_edit_timestep_draw,
    qwen_edit_to_device,
)

__all__ = [
    "build_qwen_image_step_fn",
    "qwen_image_collate_fn",
]


def qwen_image_collate_fn(batch: Any) -> Any:
    """Take the single sample through untouched — the ``collate_fn`` half of the loop seam.

    Same contract as ``qwen_edit_collate_fn`` (``qwen_edit_step.py:371-398``) for a subtler
    reason: this family has no per-slot control list, but the latent payload is still a NESTED
    dict (``{"latents": tensor, "latent_hw": (H, W)}``) that torch's default collate would recurse
    into — stacking the tensor to ``[1, C, F, H, W]`` is harmless, but converting ``latent_hw``
    ints to 0-dim tensors breaks ``_rows_and_grid``'s ``int(declared[0])`` read by TYPE on the
    rows-form path. ``batch_size`` is LOCKED at 1 (``loop.py:325``), so passing through loses
    nothing.
    """
    if not isinstance(batch, (list, tuple)) or len(batch) != 1:
        raise ValueError(
            f"qwen_image_collate_fn expected exactly one sample (batch_size is LOCKED at 1, "
            f"loop.py:325), got {type(batch).__name__} of length "
            f"{len(batch) if isinstance(batch, (list, tuple)) else 'n/a'}. A larger batch would "
            f"also break the per-step timestep draw, which is one index per STEP — see "
            f"qwen_edit_timestep_draw."
        )
    return batch[0]


def _device_conflict(strategy_device: Any, loop_device: Any) -> str | None:
    """Verbatim from ``qwen_edit_step.py:400-421`` (train-module private; house doctrine — no
    cross-family private imports; pinned equal by test). Index-normalized: ``"cuda"`` and
    ``torch.device("cuda:0")`` are the SAME device; ``cpu`` vs ``cuda`` is a split."""
    try:
        a = torch.device(strategy_device)
        b = torch.device(loop_device)
    except (TypeError, RuntimeError, ValueError):
        return f"strategy device {strategy_device!r} / loop device {loop_device!r} (unparseable)"
    if a.type != b.type:
        return f"strategy is on {a} but the loop resolved {b}"
    if a.index is not None and b.index is not None and a.index != b.index:
        return f"strategy is on {a} but the loop resolved {b}"
    return None


def build_qwen_image_step_fn(  # noqa: PLR0913 — every argument is a recipe fact with a citation
    strategy: Any,
    *,
    seed: int,
    timestep_weighting: bool = True,
    num_timesteps: int = QWEN_EDIT_NUM_TRAIN_TIMESTEPS,
    min_timestep_index: int = QWEN_EDIT_MIN_TIMESTEP_INDEX,
    max_timestep_index: int = QWEN_EDIT_MAX_TIMESTEP_INDEX,
    record: MutableSequence[QwenEditTimestepDraw] | None = None,
) -> Callable[..., torch.Tensor]:
    """Build the ``qwen_image`` per-step forward for ``train/loop.py``'s ``step_fn`` seam.

    The ``build_qwen_edit_step_fn`` closure (``qwen_edit_step.py:428-612``) with the control-block
    concerns deleted. Returned callable has EXACTLY the seam signature::

        step_fn(model, batch, schedule, rng, *, device, dtype) -> loss   (0-dim float32 scalar)

    Body, in order: move to device -> ONE timestep draw (sigma and loss weight off the SAME
    index) -> inject ``batch["sigma"]`` -> ``strategy.prepare_training_inputs`` (noise + pack, no
    control) -> bare forward (no autocast — ``QWEN_EDIT_AUTOCAST``) -> velocity loss over the
    WHOLE image stream -> multiply by the bell-curve weight (SDTrainer.py:801).

    ``schedule_`` stays deliberately unused — the qwen draw is discrete-uniform over the linear
    grid, not the LTX shifted-logit-normal (``qwen_edit_step.py:527-534`` states it; identical
    here).
    """
    if strategy is None:
        raise ValueError(
            "build_qwen_image_step_fn requires an already-constructed QwenImageStrategy — the "
            "strategy carries its own pack_fn/device/dtype so this module stays importable and "
            "testable without the model, the VAE or a config."
        )

    state: dict[str, Any] = {"steps": 0, "generator": None, "device": None}

    def _generator(device: Any) -> torch.Generator:
        """Seeded torch.Generator, built LAZILY on the loop's device (qwen_edit_step.py:506-521:
        a torch.Generator is device-bound at construction and the device only arrives per-step)."""
        if state["generator"] is None:
            generator = torch.Generator(device=device)
            generator.manual_seed(int(seed))
            state["generator"] = generator
            state["device"] = device
            return generator
        if _device_conflict(state["device"], device) is not None:
            raise RuntimeError(
                f"the training device changed mid-run: the step's generator was built on "
                f"{state['device']} at step 1 and step {state['steps']} was handed {device}. A "
                f"torch.Generator is bound to its device at construction, so continuing would "
                f"either raise inside torch.randn or silently re-seed the noise stream."
            )
        return state["generator"]

    def _qwen_image_step(
        model_: Any, batch_: Any, schedule_: Any, rng_: Any, *, device: Any, dtype: Any
    ) -> torch.Tensor:
        state["steps"] += 1
        conflict = _device_conflict(getattr(strategy, "device", device), device)
        if conflict is not None:
            raise RuntimeError(
                f"qwen_image strategy/loop device split — {conflict}. The strategy draws the "
                f"target noise on ITS device while this step builds the generator and moves the "
                f"batch onto the LOOP's. Construct QwenImageStrategy(device=...) from the same "
                f"device train_loop resolves (loop.py:296)."
            )

        batch = qwen_edit_to_device(batch_, device, dtype)
        if not isinstance(batch, dict):
            raise TypeError(
                f"qwen_image step expected a dict sample, got {type(batch).__name__}. Pass "
                f"collate_fn=qwen_image_collate_fn to train_loop — torch's default collate "
                f"recurses into the nested latent payload and converts its 'latent_hw' ints to "
                f"0-dim tensors."
            )

        # ONE draw; the sigma and the loss weight both come off its index (qwen_edit_step.py:260-278).
        draw = qwen_edit_timestep_draw(
            rng_,
            num_timesteps=num_timesteps,
            min_index=min_timestep_index,
            max_index=max_timestep_index,
            timestep_weighting=timestep_weighting,
        )
        batch["sigma"] = draw.sigma
        if record is not None:
            record.append(draw)

        inputs = strategy.prepare_training_inputs(batch, generator=_generator(device))

        realized_batch = int(inputs.video.sigma.numel())
        if realized_batch != 1:
            raise RuntimeError(
                f"realized batch size is {realized_batch}, but this step applies ONE per-timestep "
                f"loss weight to the already-reduced scalar loss — bit-identical to ai-toolkit's "
                f"per-sample weighting ONLY at batch 1 (mean([w*l]) == w*mean([l])), which "
                f"train/loop.py:325 locks. See qwen_edit_step.py:578-590 for the batching recipe "
                f"if this family is ever batched."
            )
        rows = inputs.video.latent
        if rows.ndim != 3 or rows.shape[2] != QWEN_EDIT_PATCH_DIM:
            raise RuntimeError(
                f"packed hidden_states is {tuple(rows.shape)}, expected "
                f"[1, rows, {QWEN_EDIT_PATCH_DIM}]. {QWEN_EDIT_PATCH_DIM} is img_in's input width "
                f"on the live checkpoint; a different width is a different checkpoint."
            )

        # Bare forward — no autocast (QWEN_EDIT_AUTOCAST; same checkpoint discipline, same arch).
        output = model_(**inputs.transformer_kwargs())

        # Velocity loss over the WHOLE image stream — no suffix to slice on this family.
        loss = strategy.compute_loss(inputs, output)

        # THE LOSS-WEIGHT HOOK — SDTrainer.py:801. Python float: no graph node, nothing to detach.
        return loss * draw.loss_weight

    return _qwen_image_step
