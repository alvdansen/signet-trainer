"""Family #5 train seam: hooks resolution, the seam signature, and the step's arithmetic.

The E2E test drives the REAL closure with a fake model on CPU and checks the returned scalar
against hand math — behavioural, not structural, per the house convention.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from signet_trainer.conditioning.qwen_edit_packing import qwen_edit_image_rows  # noqa: E402
from signet_trainer.conditioning.qwen_image import QwenImageStrategy  # noqa: E402
from signet_trainer.train.family_hooks import LOOP_HOOKS_BY_FAMILY, build_loop_hooks  # noqa: E402
from signet_trainer.train.qwen_edit_step import (  # noqa: E402
    _device_conflict as edit_device_conflict,
    qwen_edit_timestep_draw,
)
from signet_trainer.train.qwen_image_step import (  # noqa: E402
    _device_conflict,
    build_qwen_image_step_fn,
    qwen_image_collate_fn,
)

_C, _H, _W = 16, 8, 8
_ROWS = (_H // 2) * (_W // 2)


def _strategy(**kw) -> QwenImageStrategy:
    kw.setdefault("pack_fn", qwen_edit_image_rows)
    kw.setdefault("device", "cpu")
    kw.setdefault("dtype", torch.float32)
    return QwenImageStrategy(**kw)


def _text(n_tokens: int = 5, pad_to: int = 8, dim: int = 8) -> dict:
    mask = torch.zeros(1, pad_to, dtype=torch.int64)
    mask[:, :n_tokens] = 1
    return {"prompt_embeds": torch.randn(1, pad_to, dim), "prompt_embeds_mask": mask}


def _sample() -> dict:
    return {
        "qwen_image_latents": {"latents": torch.randn(_C, 1, _H, _W)},
        "qwen_image_conditions": _text(),
    }


# ------------------------------------------------------------------------- hooks resolution


def test_qwen_image_is_registered_and_resolves_to_the_real_pair():
    assert "qwen_image" in LOOP_HOOKS_BY_FAMILY
    hooks = build_loop_hooks("qwen_image", strategy=_strategy(), seed=42)
    assert callable(hooks.step_fn)
    assert hooks.collate_fn is qwen_image_collate_fn


def test_missing_required_kwargs_raise_by_name():
    with pytest.raises(ValueError, match=r"requires \['seed'\]"):
        build_loop_hooks("qwen_image", strategy=_strategy())
    with pytest.raises(ValueError, match=r"requires \['strategy'\]"):
        build_loop_hooks("qwen_image", seed=42)


def test_the_hooks_match_the_loops_own_step_fn_signature():
    """The seam is positional-then-keyword-only; a drift here fails at loop.py:351, mid-run."""
    import inspect

    hooks = build_loop_hooks("qwen_image", strategy=_strategy(), seed=42)
    params = inspect.signature(hooks.step_fn).parameters
    positional = [n for n, p in params.items() if p.kind is p.POSITIONAL_OR_KEYWORD]
    kwonly = [n for n, p in params.items() if p.kind is p.KEYWORD_ONLY]
    assert len(positional) == 4  # model, batch, schedule, rng
    assert kwonly == ["device", "dtype"]


# ----------------------------------------------------------------------------- the collate


def test_collate_is_the_identity_on_a_single_sample_and_refuses_more():
    sample = _sample()
    assert qwen_image_collate_fn([sample]) is sample
    with pytest.raises(ValueError, match="LOCKED at 1"):
        qwen_image_collate_fn([sample, sample])


# --------------------------------------------------------------------- the step, end to end


def test_step_returns_the_weighted_whole_stream_velocity_loss():
    """THE load-bearing E2E. With a zero-output model the loss is ``mean(velocity_target²)``,
    and the step returns it multiplied by the bell-curve weight of the SAME drawn index.

    The draw is replayed with an identically-seeded rng — the same-index property is exactly what
    ``QwenEditTimestepDraw`` exists to guarantee.

    MUTATION: multiply by the weight of a different index (e.g. ``draw.index - 1``) or drop the
    multiply → red.
    """
    step = build_qwen_image_step_fn(_strategy(), seed=7)

    class ZeroModel:
        def __call__(self, **kwargs):
            hs = kwargs["hidden_states"]
            return (torch.zeros_like(hs),)

    rng = np.random.default_rng(123)
    expected_draw = qwen_edit_timestep_draw(np.random.default_rng(123))

    sample = _sample()
    loss = step(ZeroModel(), sample, None, rng, device="cpu", dtype=torch.float32)

    # Reproduce the strategy's own math: sigma from the replayed draw, noise from an identically
    # seeded generator (the closure seeds torch.Generator("cpu") with `seed`).
    packed = qwen_edit_image_rows(sample["qwen_image_latents"]["latents"].float())
    g = torch.Generator(device="cpu").manual_seed(7)
    noise = torch.randn(packed.shape, dtype=torch.float32, generator=g)
    velocity = noise - packed
    hand = (velocity.float().pow(2)).mean() * expected_draw.loss_weight
    assert torch.allclose(loss, hand, atol=1e-5)


def test_timestep_weighting_false_is_exactly_weight_one():
    class ZeroModel:
        def __call__(self, **kwargs):
            return (torch.zeros_like(kwargs["hidden_states"]),)

    weighted = build_qwen_image_step_fn(_strategy(), seed=7, timestep_weighting=True)
    unweighted = build_qwen_image_step_fn(_strategy(), seed=7, timestep_weighting=False)
    draw = qwen_edit_timestep_draw(np.random.default_rng(5))
    sample = _sample()  # ONE sample — comparing losses on different random data proves nothing
    lw = weighted(ZeroModel(), dict(sample), None, np.random.default_rng(5), device="cpu", dtype=torch.float32)
    lu = unweighted(ZeroModel(), dict(sample), None, np.random.default_rng(5), device="cpu", dtype=torch.float32)
    assert torch.allclose(lw, lu * draw.loss_weight, atol=1e-6)


def test_the_draw_is_recorded_when_a_sink_is_supplied():
    record: list = []

    class ZeroModel:
        def __call__(self, **kwargs):
            return (torch.zeros_like(kwargs["hidden_states"]),)

    step = build_qwen_image_step_fn(_strategy(), seed=7, record=record)
    step(ZeroModel(), _sample(), None, np.random.default_rng(1), device="cpu", dtype=torch.float32)
    assert len(record) == 1 and 0.0 < record[0].sigma <= 1.0


def test_strategy_is_required():
    with pytest.raises(ValueError, match="already-constructed QwenImageStrategy"):
        build_qwen_image_step_fn(None, seed=1)


def test_device_conflict_copy_matches_qwen_edit():
    """The copied private is pinned equal to its source (the drift alarm)."""
    cases = [("cpu", "cpu"), ("cpu", "cuda"), ("cuda", "cuda:0"), ("cuda:0", "cuda:1"), (object(), "cpu")]
    for a, b in cases:
        assert _device_conflict(a, b) == edit_device_conflict(a, b)
