"""The native multi-corpus path: provenance, mixture-proportion draw, and the census.

Behavioural, not structural. Each test below fails if the behaviour it names is reverted — see the
mutation notes on the load-bearing ones, which say WHICH edit turns them red. A test that only
greps the source would survive an inverted comparison, which is the failure mode review killed
several of during the 2026-08-18 campaign.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from signet_trainer.data.multisource_native import (  # noqa: E402
    PROVENANCE_KEY,
    MixtureSampler,
    MultiSourceDataset,
    SourceCensus,
    census,
    format_census,
)


class _FakeCorpus:
    """Stands in for a ``PrecomputedDataset``: len + dict-yielding __getitem__ is the whole seam."""

    def __init__(self, n: int, tag: str) -> None:
        self.n, self.tag = n, tag

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        return {"latents": torch.zeros(2), "idx": i, "tag": self.tag}


def _ds() -> MultiSourceDataset:
    return MultiSourceDataset(
        [_FakeCorpus(100, "a"), _FakeCorpus(10, "b"), _FakeCorpus(4, "c")],
        ["big", "small", "tiny"],
    )


# --------------------------------------------------------------- 1. per-source provenance


def test_every_sample_carries_the_id_of_the_corpus_it_came_from():
    ds = _ds()
    assert ds[0][PROVENANCE_KEY] == "big"
    assert ds[105][PROVENANCE_KEY] == "small"  # 100 + 5
    assert ds[112][PROVENANCE_KEY] == "tiny"  # 110 + 2


def test_provenance_survives_alongside_the_payload():
    """The stamp must ADD to the batch, never replace it — a stamp that ate the latents would be
    caught by training, but one that ate a sibling key might not be."""
    item = _ds()[0]
    assert "latents" in item and "idx" in item
    assert item[PROVENANCE_KEY] == "big"


def test_locate_is_the_single_mapping_the_sampler_and_census_share():
    ds = _ds()
    assert ds.locate(0) == (0, 0)
    assert ds.locate(99) == (0, 99)
    assert ds.locate(100) == (1, 0)
    assert ds.locate(110) == (2, 0)
    with pytest.raises(IndexError):
        ds.locate(len(ds))


# ------------------------------------------------- 2. num_repeats AS MIXTURE PROPORTION


def test_declared_share_is_honoured_independently_of_corpus_size():
    """THE load-bearing test. ``tiny`` holds 4 of 114 samples (3.5%) but declares the same weight as
    ``small``, so it must win ~10% of the steps.

    This is the whole difference between the two readings of ``num_repeats``. Under musubi's
    EPOCH reading, exposure is ``len(corpus) * num_repeats`` and ``big`` would dominate by size.
    Under signet's STEP reading it is share-of-steps and size is irrelevant.

    MUTATION: weight the draw by corpus length (e.g. multiply each probability by
    ``dataset.lengths[i]`` in ``MixtureSampler.__init__``) and ``tiny`` collapses to ~0.4% —
    this assertion goes red.
    """
    rows = census(MixtureSampler(_ds(), weights=[8, 1, 1], num_samples=4000, seed=42))
    by_id = {r.source_id: r for r in rows}
    assert by_id["big"].realised_share == pytest.approx(0.80, abs=0.03)
    assert by_id["small"].realised_share == pytest.approx(0.10, abs=0.03)
    assert by_id["tiny"].realised_share == pytest.approx(0.10, abs=0.03)
    # ...and the tiny corpus is over-drawn relative to the samples it holds, by design.
    assert by_id["tiny"].realised_share > by_id["tiny"].samples / len(_ds())


def test_equal_weights_give_equal_shares_not_size_proportional_ones():
    rows = census(MixtureSampler(_ds(), weights=[1, 1, 1], num_samples=3000, seed=3))
    for r in rows:
        assert r.realised_share == pytest.approx(1 / 3, abs=0.03)


def test_the_draw_is_deterministic_under_a_seed_and_varies_across_seeds():
    ds = _ds()
    a = list(MixtureSampler(ds, [8, 1, 1], 60, seed=7))
    b = list(MixtureSampler(ds, [8, 1, 1], 60, seed=7))
    c = list(MixtureSampler(ds, [8, 1, 1], 60, seed=8))
    assert a == b, "same seed must reproduce the mixture, or two runs are not comparable"
    assert a != c


def test_every_drawn_index_is_in_range():
    ds = _ds()
    assert all(0 <= i < len(ds) for i in MixtureSampler(ds, [3, 2, 1], 500, seed=11))


# --------------------------------------------------------- 3. the census makes collapse VISIBLE


def test_census_reports_intended_beside_realised():
    rows = census(MixtureSampler(_ds(), weights=[8, 1, 1], num_samples=2000, seed=5))
    assert {r.source_id for r in rows} == {"big", "small", "tiny"}
    for r in rows:
        assert 0.0 <= r.realised_share <= 1.0
        assert r.drift == pytest.approx(r.realised_share - r.intended_share)
    assert sum(r.realised_share for r in rows) == pytest.approx(1.0, abs=1e-9)


def test_a_uniform_draw_under_unequal_weights_is_called_out():
    """The silent-collapse case: a mixture that quietly went uniform trains fine and looks normal.

    MUTATION: drop the ``and not equal_weights`` clause in ``format_census`` and this stays green
    while :func:`test_an_honest_uniform_mixture_is_not_flagged` goes red; delete the whole warning
    branch and this one goes red. Both directions are covered.
    """
    forged = [
        SourceCensus("big", 100, 8, 0.80, 0.34),
        SourceCensus("small", 10, 1, 0.10, 0.33),
        SourceCensus("tiny", 4, 1, 0.10, 0.33),
    ]
    out = format_census(forged)
    assert "UNIFORM" in out
    assert "do not spend on this run" in out


def test_an_honest_uniform_mixture_is_not_flagged():
    """Equal weights SHOULD draw uniformly — warning there would train the reader to ignore it."""
    rows = census(MixtureSampler(_ds(), weights=[1, 1, 1], num_samples=3000, seed=9))
    assert "UNIFORM" not in format_census(rows)


def test_a_healthy_weighted_mixture_is_not_flagged():
    rows = census(MixtureSampler(_ds(), weights=[8, 1, 1], num_samples=3000, seed=13))
    assert "UNIFORM" not in format_census(rows)


def test_census_states_which_reading_of_num_repeats_is_in_force():
    """The rendered line must name the semantics, because the same field means something else on
    the musubi runner and a reader with one config open cannot tell which they are looking at."""
    out = format_census(census(MixtureSampler(_ds(), [2, 1, 1], 400, seed=1)))
    assert "MIXTURE PROPORTION" in out


# ------------------------------------------------------------------------------ 4. the guards


def test_duplicate_source_ids_are_refused():
    with pytest.raises(ValueError, match="duplicate source id"):
        MultiSourceDataset([_FakeCorpus(5, "a"), _FakeCorpus(5, "b")], ["same", "same"])


def test_an_empty_corpus_is_refused_rather_than_dropped():
    with pytest.raises(ValueError, match="ZERO samples"):
        MultiSourceDataset([_FakeCorpus(5, "a"), _FakeCorpus(0, "b")], ["ok", "empty"])


def test_id_count_must_match_dataset_count():
    with pytest.raises(ValueError, match="source id"):
        MultiSourceDataset([_FakeCorpus(5, "a")], ["one", "two"])


def test_a_zero_weight_source_is_refused():
    with pytest.raises(ValueError, match="num_repeats must be"):
        MixtureSampler(_ds(), weights=[1, 0, 1], num_samples=10)


def test_weight_count_must_match_source_count():
    with pytest.raises(ValueError, match="weight"):
        MixtureSampler(_ds(), weights=[1, 1], num_samples=10)


def test_num_samples_must_be_positive():
    with pytest.raises(ValueError, match="num_samples"):
        MixtureSampler(_ds(), weights=[1, 1, 1], num_samples=0)


def test_a_corpus_yielding_a_non_dict_is_refused_with_its_id():
    class Bad:
        def __len__(self):
            return 2

        def __getitem__(self, i):
            return torch.zeros(2)

    ds = MultiSourceDataset([Bad()], ["bad"])
    with pytest.raises(TypeError, match="bad"):
        _ = ds[0]
