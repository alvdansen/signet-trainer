"""``data/multisource.resolve_train_corpus`` — the single train-stage corpus resolver (W3).

Every native train arm now builds its corpus through this one function, so THIS file is where the
two contracts are pinned: (1) ``sources`` ABSENT is the byte-identical single-root path (same
root, same ``data_sources`` map, same ``strict`` flag, ``sampler=None`` so the loop keeps its
seeded shuffle); (2) ``sources`` DECLARED is the weighted mixture over per-source roots resolved
by ``resolve_cache_root`` — declared ``cache_root`` or the derived ``<data_root>/cache/<id>`` —
with ``data_sources``/``strict`` threaded to EVERY per-source dataset and the census printed.

``PrecomputedDataset`` is faked via monkeypatch (the function imports it call-time from
``data.precomputed``), so no cache layout is needed on disk and the assertions are about the
WIRING, not the dataset internals (those have their own suite).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")  # MultiSourceDataset/MixtureSampler are torch-backed

from signet_trainer.data import multisource as ms  # noqa: E402
from signet_trainer.data.multisource_native import (  # noqa: E402
    MixtureSampler,
    MultiSourceDataset,
)


class _FakePD:
    """Records construction args; three constant samples."""

    calls: list[tuple[str, object, bool]] = []

    def __init__(self, data_root, data_sources=None, *, strict=False):
        type(self).calls.append((data_root, data_sources, strict))
        self.data_root = data_root

    def __len__(self):
        return 3

    def __getitem__(self, i):
        return {"idx": i, "root": self.data_root}


@pytest.fixture()
def fake_pd(monkeypatch):
    _FakePD.calls = []
    monkeypatch.setattr("signet_trainer.data.precomputed.PrecomputedDataset", _FakePD)
    return _FakePD


class _Spec:
    def __init__(self, sid, repeats, cache_root=None):
        self.id = sid
        self.num_repeats = repeats
        self._cache_root = cache_root

    def resolve_cache_root(self, data_root: str) -> str:
        # mirrors SourceSpec: declared root wins, else the derived <data_root>/cache/<id>
        return self._cache_root if self._cache_root is not None else f"{data_root}/cache/{self.id}"


def _config(sources, *, root="/vol/pre", strict=True, max_steps=40, seed=3):
    return SimpleNamespace(
        data=SimpleNamespace(
            sources=sources, preprocessed_data_root=root, strict_precomputed_pairing=strict
        ),
        model=SimpleNamespace(family="ltx"),
        training=SimpleNamespace(max_steps=max_steps, seed=seed),
    )


def test_absent_sources_is_the_byte_identical_single_root_path(fake_pd) -> None:
    dmap = {"latents": "latent_conditions"}
    dataset, sampler = ms.resolve_train_corpus(_config(None), data_sources=dmap)
    assert sampler is None, "no sampler -> the loop keeps its seeded-shuffle path"
    assert isinstance(dataset, _FakePD)
    assert fake_pd.calls == [("/vol/pre", dmap, True)], (
        "root, data_sources map and strict flag must reach the dataset EXACTLY as before W3"
    )


def test_declared_sources_build_the_mixture_over_resolved_per_source_roots(fake_pd, capsys) -> None:
    specs = [_Spec("big", 8, cache_root="/vol/pre/cache_big"), _Spec("tiny", 1)]
    dataset, sampler = ms.resolve_train_corpus(
        _config(specs), data_sources=["latents"], arm="ltx25_train"
    )
    assert isinstance(dataset, MultiSourceDataset)
    assert isinstance(sampler, MixtureSampler)
    # declared cache_root wins; the unnamed source derives <data_root>/cache/<id> — and BOTH get
    # the same data_sources map and strict flag (a 3-source cache layout reads identically under
    # every source root).
    assert fake_pd.calls == [
        ("/vol/pre/cache_big", ["latents"], True),
        ("/vol/pre/cache/tiny", ["latents"], True),
    ]
    # the mixture draws exactly max_steps indices — num_repeats read as PROPORTION of the budget
    assert len(list(sampler)) == 40
    # provenance rides every sample
    assert dataset[0]["source_id"] == "big"
    # the census is PRINTED before any spend, so a silently-uniform draw is visible in the log
    out = capsys.readouterr().out
    assert "MIXTURE" in out and "big" in out and "tiny" in out


def test_the_mixture_realises_num_repeats_as_proportion_not_run_length(fake_pd) -> None:
    """The documented musubi divergence, asserted on the draw itself: equal-size corpora at 3:1
    repeats split the FIXED step budget ~3:1 — the wall clock (num_samples) is unmoved."""
    specs = [_Spec("a", 3), _Spec("b", 1)]
    _, sampler = ms.resolve_train_corpus(_config(specs, max_steps=400))
    idx = list(sampler)
    assert len(idx) == 400, "the budget is FIXED — repeats must not lengthen the run"
    share_a = sum(1 for i in idx if i < 3) / 400  # source a holds dataset indices 0..2
    assert share_a == pytest.approx(0.75, abs=0.06)
