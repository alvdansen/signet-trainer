"""Native wan strategy + step — the oracle-parity math, pinned on tiny CPU tensors.

Provenance: musubi @8934cfb Branch B (``ss_timestep_sampling = sigma``, measured from the oracle
artifact's own metadata) — uniform sigma on the 1/1000 grid, NO shift, ``noisy = sigma*noise +
(1-sigma)*latents``, ``target = noise - latents``, plain MSE. Every assertion here names the
divergence it guards (a flipped target, a shifted draw, a +1 timestep, a masked loss).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from signet_trainer.conditioning.wan import (  # noqa: E402
    WAN_LORA_TARGET_REGEX,
    WAN_TEXT_DIM,
    WAN_TEXT_LEN,
    WanStrategy,
)
from signet_trainer.train.wan_step import (  # noqa: E402
    WAN_NUM_TRAIN_TIMESTEPS,
    build_wan_step_fn,
    wan_collate_fn,
)


def _strategy() -> WanStrategy:
    return WanStrategy(device="cpu", dtype=torch.float32)


# ------------------------------------------------------------------ strategy: text


def test_pad_text_zero_pads_to_512_and_batches():
    ragged = torch.randn(7, WAN_TEXT_DIM)
    padded = _strategy().pad_text(ragged)
    assert padded.shape == (1, WAN_TEXT_LEN, WAN_TEXT_DIM)
    assert torch.equal(padded[0, :7], ragged)
    assert padded[0, 7:].abs().sum() == 0, "musubi re-pads with ZEROS, unmasked — the parity move"


def test_pad_text_refuses_wrong_shapes():
    with pytest.raises(ValueError, match="UNPADDED"):
        _strategy().pad_text(torch.randn(1, 7, WAN_TEXT_DIM))
    with pytest.raises(ValueError, match="truncates"):
        _strategy().pad_text(torch.randn(WAN_TEXT_LEN + 1, WAN_TEXT_DIM))


# ------------------------------------------------------------------ strategy: noising + target


def test_noising_is_noise_ward_and_target_is_noise_minus_latents():
    strategy = _strategy()
    latents = torch.randn(16, 3, 4, 4)
    generator = torch.Generator().manual_seed(0)
    sigma = torch.tensor([0.25])
    noisy, target, noise = strategy.prepare_training_inputs(latents, sigma, generator)
    assert noisy.shape == (1, 16, 3, 4, 4) and target.shape == (1, 16, 3, 4, 4)
    expected = 0.25 * noise.float() + 0.75 * latents.float()
    assert torch.allclose(noisy[0].float(), expected, atol=1e-6), (
        "noise-ward convention: sigma multiplies the NOISE (trainer_base.py:748) — the flipped "
        "form trains the ODE backwards at an ordinary loss"
    )
    assert torch.allclose(target[0], noise.float() - latents.float()), (
        "target = noise - latents (wan_train_network.py:714) — sign flipped is the same defect"
    )
    assert target.dtype == torch.float32


def test_sigma_one_is_pure_noise():
    strategy = _strategy()
    latents = torch.randn(16, 1, 2, 2)
    generator = torch.Generator().manual_seed(1)
    noisy, _, noise = strategy.prepare_training_inputs(latents, torch.tensor([1.0]), generator)
    assert torch.allclose(noisy[0].float(), noise.float(), atol=1e-6)


def test_loss_is_plain_mse_no_masking_no_weighting():
    strategy = _strategy()
    pred = torch.zeros(1, 16, 2, 2, 2)
    target = torch.full((1, 16, 2, 2, 2), 2.0)
    assert strategy.loss(pred, target).item() == pytest.approx(4.0)
    with pytest.raises(ValueError, match="shape"):
        strategy.loss(torch.zeros(1, 16, 2, 2, 1), target)


# ------------------------------------------------------------------ the step


class _EchoModel:
    """Records the call; returns a pred of the noisy input's shape (what a DiT returns)."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(self, *, hidden_states, timestep, encoder_hidden_states, return_dict):
        self.calls.append(
            {
                "hidden_states": hidden_states,
                "timestep": timestep,
                "encoder_hidden_states": encoder_hidden_states,
                "return_dict": return_dict,
            }
        )
        return (hidden_states.float() * 0.0,)


def _batch() -> dict:
    return {
        "latent_conditions": {"latents": torch.randn(16, 3, 4, 4)},
        "text_conditions": {"t5_embeds": torch.randn(9, WAN_TEXT_DIM)},
    }


def test_the_step_draws_on_the_grid_with_no_shift_and_no_plus_one():
    model = _EchoModel()
    step = build_wan_step_fn(_strategy(), seed=7, transformer_dtype=torch.float32)
    for _ in range(50):
        loss = step(model, _batch(), None, None, device="cpu", dtype=None)
        assert loss.ndim == 0
    ts = torch.cat([c["timestep"] for c in model.calls])
    # model_t = 1000 * sigma with sigma = 1 - i/1000: integer-valued, in [1, 1000]. A +1 would
    # push past 1000; a shift would bend values OFF the integer grid.
    assert torch.all(ts >= 1.0) and torch.all(ts <= float(WAN_NUM_TRAIN_TIMESTEPS))
    assert torch.allclose(ts, ts.round(), atol=1e-4), "shifted draws leave the 1/1000 grid"
    assert ts.unique().numel() > 10, "50 draws collapsing to a few values is not a uniform draw"


def test_the_step_pads_text_and_is_reproducible_from_its_seed():
    batch = _batch()
    losses = []
    for _ in range(2):
        model = _EchoModel()
        step = build_wan_step_fn(_strategy(), seed=11, transformer_dtype=torch.float32)
        losses.append(step(model, batch, None, None, device="cpu", dtype=None).item())
        ehs = model.calls[0]["encoder_hidden_states"]
        assert ehs.shape == (1, WAN_TEXT_LEN, WAN_TEXT_DIM)
        assert model.calls[0]["return_dict"] is False
    assert losses[0] == losses[1], "one seeded generator owns sigma AND noise — same seed, same run"


def test_collate_unwraps_without_restructuring():
    sample = _batch()
    assert wan_collate_fn([sample]) is sample


# ------------------------------------------------------------------ the target regex

def test_the_target_regex_selects_exactly_the_ten_measured_linears_per_block():
    """Measured on WanTransformer3DModel (tiny config): 10 Linears per block mapping 1:1 onto
    musubi's 10 targeted Linears; nothing outside blocks. (x40 on t2v-14B = the oracle's 400.)"""
    import re

    diffusers = pytest.importorskip("diffusers")
    import torch.nn as nn

    model = diffusers.WanTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=8,
        in_channels=16, out_channels=16, text_dim=32, freq_dim=32, ffn_dim=32,
        num_layers=2, cross_attn_norm=True, qk_norm="rms_norm_across_heads", eps=1e-6,
    )
    pattern = re.compile(WAN_LORA_TARGET_REGEX)
    selected = sorted(
        name for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and pattern.fullmatch(name)
    )
    per_block = [n for n in selected if n.startswith("blocks.0.")]
    assert len(per_block) == 10 and len(selected) == 20
    assert not any("condition_embedder" in n or n == "proj_out" for n in selected), (
        "musubi's exclusion regex drops embedders/head — the regex must too"
    )
