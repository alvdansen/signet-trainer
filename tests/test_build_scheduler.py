"""``build_scheduler`` honours ``training.scheduler`` — the defect the Bruno realism audit found.

THE FAILURE THIS PREVENTS (2026-09-03). ``train/loop.py::build_scheduler`` never read
``config.training.scheduler``; it always built the cosine arm with a ``min_lr_ratio`` floor. Thirteen
configs declaring ``scheduler: constant`` — all four Bruno v9 training stages among them — silently
ran a decay from 5e-5 to 5e-7 inside each stage, then the next warm-started stage restarted at
full LR. The field was a bare ``str`` and nothing under tests/ touched ``build_scheduler`` at all, so
the defect had no way to be seen except in a training curve nobody plotted.

Zero GPU, zero spend: a one-parameter optimizer and the closed-form lambda.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from signet_trainer.train.loop import SCHEDULERS, build_scheduler


def _config(scheduler: str, *, min_lr_ratio: float = 0.01, warmup_steps: int = 0):
    return SimpleNamespace(training=SimpleNamespace(scheduler=scheduler, min_lr_ratio=min_lr_ratio, warmup_steps=warmup_steps))


def _lambda(config, total_steps: int):
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = build_scheduler(opt, config, total_steps=total_steps)
    return sched.lr_lambdas[0]


def test_constant_holds_the_peak_lr_at_every_step() -> None:
    f = _lambda(_config("constant"), total_steps=1000)
    assert all(f(s) == 1.0 for s in (0, 1, 250, 500, 999, 1000))


def test_cosine_decays_to_the_floor_at_the_last_step() -> None:
    f = _lambda(_config("cosine_with_min_lr", min_lr_ratio=0.01), total_steps=1000)
    assert f(0) == 1.0
    assert math.isclose(f(500), 0.5, abs_tol=1e-9)
    assert f(1000) == 0.01
    assert f(1000) < f(750) < f(500) < f(250) < f(0)


def test_min_lr_ratio_one_is_the_old_workaround_and_still_yields_constant() -> None:
    """The two campaign configs rely on this; it must keep meaning what they say it means."""
    f = _lambda(_config("cosine_with_min_lr", min_lr_ratio=1.0), total_steps=1000)
    assert all(f(s) == 1.0 for s in (0, 500, 1000))


def test_warmup_ramps_on_both_arms() -> None:
    for name in SCHEDULERS:
        f = _lambda(_config(name, warmup_steps=10), total_steps=100)
        assert f(0) == 0.0 and math.isclose(f(5), 0.5) and f(10) == 1.0, name


def test_an_unknown_schedule_is_refused_by_the_builder() -> None:
    with pytest.raises(ValueError, match="training.scheduler='cosine' is not a schedule"):
        _lambda(_config("cosine"), total_steps=10)


def test_the_schema_refuses_an_unknown_schedule_at_load() -> None:
    """Belt and braces: the builder's refusal is the last line; the Literal is the first."""
    from pydantic import ValidationError

    from signet_trainer.config.schema import TrainingConfig

    # max_steps is the model's only required field; pin it so the ONLY thing under test is the Literal.
    with pytest.raises(ValidationError) as excinfo:
        TrainingConfig(max_steps=10, scheduler="cosine")
    assert [e["loc"] for e in excinfo.value.errors()] == [("scheduler",)]
    assert TrainingConfig(max_steps=10, scheduler="constant").scheduler == "constant"
    assert TrainingConfig(max_steps=10).scheduler == "cosine_with_min_lr"


def test_the_legal_set_is_single_sourced() -> None:
    from typing import get_args

    from signet_trainer.config.schema import TrainingConfig

    assert set(get_args(TrainingConfig.model_fields["scheduler"].annotation)) == set(SCHEDULERS)
