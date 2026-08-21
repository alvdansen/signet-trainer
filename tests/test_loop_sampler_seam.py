"""The loop's third family-agnostic seam: an injected sampler drives WHICH index each step draws.

End-to-end through the REAL ``train_loop`` with the REAL ``MultiSourceDataset``/``MixtureSampler``
— the wiring that makes native multi-source trainable, proven at the loop boundary rather than at
the sampler's unit level (tests/test_multisource_native.py already covers that).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from signet_trainer.data.multisource_native import (  # noqa: E402
    MixtureSampler,
    MultiSourceDataset,
)
from signet_trainer.train import loop as loop_mod  # noqa: E402
from signet_trainer.train.flow_match import FlowMatchingSchedule  # noqa: E402


class _Corpus:
    def __init__(self, n: int, tag: str) -> None:
        self._n, self._tag = n, tag

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, i: int) -> dict:
        return {"idx": i, "tag": self._tag, "x": torch.zeros(1)}


class _CkptManager:
    def resume(self, model, optimizer, scheduler):  # noqa: ANN001
        return 0

    def save(self, *a, **k):  # noqa: ANN002, ANN003
        pass


class _Optim:
    def step(self) -> None:
        pass

    def zero_grad(self) -> None:
        pass


class _Sched:
    def step(self) -> None:
        pass


def _config(seed: int, max_steps: int) -> SimpleNamespace:
    return SimpleNamespace(
        training=SimpleNamespace(
            mixed_precision="fp32", seed=seed, max_steps=max_steps,
            gradient_accumulation_steps=1, max_grad_norm=1.0, checkpoint_every=100000,
            checkpoint_expected_minutes=None, checkpoint_stall_multiplier=2.5,
        ),
    )


def _run(sampler, dataset, max_steps: int, collate=None) -> list[str]:
    param = nn.Parameter(torch.zeros(1))

    class _Model:
        def parameters(self):
            return iter([param])

    seen: list[str] = []

    def _step_fn(model, batch, schedule, rng, *, device, dtype):  # noqa: ANN001
        seen.append(batch["source_id"])
        return (param * 2).sum()

    loop_mod.train_loop(
        _Model(), dataset, _Optim(), _Sched(),
        FlowMatchingSchedule(uniform_prob=0.0), _CkptManager(),
        _config(seed=7, max_steps=max_steps),
        checkpoints_vol=None, step_fn=_step_fn,
        collate_fn=collate if collate is not None else (lambda b: b[0]),
        sampler=sampler,
    )
    return seen


def test_the_injected_mixture_drives_the_loops_draw():
    """THE load-bearing wiring test: the declared 8/1/1 mixture is what the LOOP realises —
    a small heavily-weighted corpus wins its share of STEPS regardless of its sample count.

    MUTATION: drop ``sampler=sampler`` from the DataLoader construction in loop.py (shuffle path
    regardless) → shares collapse to size-proportional (100/114 ≈ 88% for 'big') → red.
    """
    ds = MultiSourceDataset(
        [_Corpus(100, "a"), _Corpus(10, "b"), _Corpus(4, "c")], ["big", "small", "tiny"]
    )
    steps = 600
    sampler = MixtureSampler(ds, weights=[8, 1, 1], num_samples=steps, seed=11)
    seen = _run(sampler, ds, max_steps=steps)
    assert len(seen) == steps
    share = {sid: seen.count(sid) / steps for sid in ("big", "small", "tiny")}
    assert share["big"] == pytest.approx(0.80, abs=0.05)
    assert share["small"] == pytest.approx(0.10, abs=0.05)
    assert share["tiny"] == pytest.approx(0.10, abs=0.05)
    # the tiny corpus is over-drawn relative to the samples it holds — the mixture reading.
    assert share["tiny"] > 4 / len(ds)


def test_the_sampler_path_is_reproducible_from_its_own_seed():
    ds = MultiSourceDataset([_Corpus(6, "a"), _Corpus(3, "b")], ["x", "y"])
    a = _run(MixtureSampler(ds, [1, 1], 40, seed=3), ds, 40)
    b = _run(MixtureSampler(ds, [1, 1], 40, seed=3), ds, 40)
    assert a == b


def test_the_default_path_still_shuffles_without_a_sampler():
    """sampler=None must keep the seeded-shuffle behaviour — the byte-compat direction."""
    param = nn.Parameter(torch.zeros(1))

    class _Model:
        def parameters(self):
            return iter([param])

    class _Plain:
        def __len__(self):
            return 4

        def __getitem__(self, i):
            return {"idx": i, "x": torch.zeros(1)}

    seen: list[int] = []

    def _step_fn(model, batch, schedule, rng, *, device, dtype):  # noqa: ANN001
        seen.append(int(batch["idx"][0]))
        return (param * 2).sum()

    loop_mod.train_loop(
        _Model(), _Plain(), _Optim(), _Sched(),
        FlowMatchingSchedule(uniform_prob=0.0), _CkptManager(), _config(seed=7, max_steps=4),
        checkpoints_vol=None, step_fn=_step_fn,
    )
    assert sorted(seen) == [0, 1, 2, 3]  # one epoch, every index once — RandomSampler semantics
