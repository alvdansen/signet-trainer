"""data.multisource_native — the torch-side of native multi-corpus training.

**Import tier: HEAVY.** This module imports ``torch`` at module scope and is therefore imported
FUNCTION-LOCALLY by :func:`signet_trainer.data.multisource.build_native_source_datasets`.
``data/multisource.py`` itself must stay stdlib-only because ``config/schema.py:88`` imports
``NATIVE_FAMILIES`` from it at module scope — dragging torch into the config import closure is the
BK-01 landmine (``config/validators.py:69-72`` states it for the same reason).

What this lands
---------------
The three things ``build_native_source_datasets``'s own ``NotImplementedError`` named, in its order:

1. **A multi-corpus dataset with per-source provenance** (:class:`MultiSourceDataset`).
2. **A weighted sampler that reads ``num_repeats`` as a MIXTURE PROPORTION**
   (:class:`MixtureSampler`).
3. **A per-source census line so a silently-uniform draw is visible** (:class:`SourceCensus`,
   :func:`census`, :func:`format_census`).

Why ``num_repeats`` needs two readings, not one
-----------------------------------------------
On musubi's EPOCH-driven loop ``num_repeats`` is a **run-length**: the corpus is walked N times per
epoch, so total exposure is ``len(corpus) * num_repeats`` and the loop terminates on epochs. On
signet's STEP-driven loop there are no epochs to lengthen — the run ends at ``training.max_steps``
regardless — so the only thing a per-source weight can mean is **what share of those steps this
corpus wins**. Same field, two incommensurable quantities; that collision is why
``config/schema.py`` refused source lists on native families rather than guessing.

This module fixes the native reading as MIXTURE PROPORTION and makes it *observable* rather than
merely documented. The musubi runner keeps the epoch reading, unchanged.

Why the census is not optional decoration
------------------------------------------
A mixture that silently collapsed to uniform produces a perfectly ordinary loss curve and a
plausible adapter. Nothing downstream fails. The only way to see it is to state the INTENDED share
and the REALISED share side by side and let them disagree out loud — the same "print both so the
difference is visible rather than assumed away" doctrine ``cost.format_wan_batch_line`` applies to
the epoch/step mismatch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Sequence

import torch
from torch.utils.data import Dataset, Sampler

__all__ = [
    "PROVENANCE_KEY",
    "MixtureSampler",
    "MultiSourceDataset",
    "SourceCensus",
    "census",
    "format_census",
]

#: Key added to every batch dict naming the corpus the sample came from. A STRING id rather than an
#: integer index: an index is only meaningful against a source ORDER, and a reordered config would
#: silently re-label every downstream provenance record.
PROVENANCE_KEY = "source_id"


class MultiSourceDataset(Dataset):
    """N precomputed corpora addressed as one, with the origin of every sample preserved.

    Each ``SourceSpec`` carries its own ``cache_root``, so each corpus is an independent
    ``PrecomputedDataset``. This wraps them behind one flat index and stamps ``source_id`` onto
    every item it returns.

    The stamp is the point. Without it a mixture is unauditable after the fact: the loss curve
    cannot tell you which corpus produced which step, so neither a census nor a post-hoc provenance
    record could be written honestly.
    """

    def __init__(self, datasets: Sequence[Any], source_ids: Sequence[str]) -> None:
        source_ids = list(source_ids)
        datasets = list(datasets)
        if len(datasets) != len(source_ids):
            raise ValueError(
                f"MultiSourceDataset: {len(datasets)} dataset(s) but {len(source_ids)} source id(s) "
                f"— they are zipped positionally, so a length mismatch would mis-attribute every "
                f"sample's provenance."
            )
        if not datasets:
            raise ValueError("MultiSourceDataset: no sources — nothing to train on.")
        dupes = sorted({i for i in source_ids if source_ids.count(i) > 1})
        if dupes:
            raise ValueError(
                f"MultiSourceDataset: duplicate source id(s) {dupes} — provenance stamps would be "
                f"ambiguous and the census would silently sum two corpora into one row."
            )
        self.datasets = datasets
        self.source_ids = source_ids
        self.lengths = [len(d) for d in self.datasets]
        empty = [sid for sid, n in zip(self.source_ids, self.lengths) if n == 0]
        if empty:
            raise ValueError(
                f"MultiSourceDataset: source(s) {empty} resolved to ZERO samples. A weighted draw "
                f"from an empty corpus cannot be satisfied, and silently dropping it would make the "
                f"realised mixture differ from the declared one with nothing to show for it."
            )
        # Flat index -> (source position, local index), precomputed once.
        self.offsets: list[int] = []
        running = 0
        for n in self.lengths:
            self.offsets.append(running)
            running += n
        self._total = running

    def __len__(self) -> int:
        return self._total

    def locate(self, index: int) -> tuple[int, int]:
        """Flat index -> ``(source position, local index)``.

        Public so the sampler and the census agree on the mapping rather than each re-deriving it —
        two independent derivations of the same mapping is how a census comes to describe a draw
        that did not happen.
        """
        if index < 0 or index >= self._total:
            raise IndexError(f"index {index} out of range for {self._total} sample(s)")
        for pos in range(len(self.lengths) - 1, -1, -1):
            if index >= self.offsets[pos]:
                return pos, index - self.offsets[pos]
        raise IndexError(index)  # unreachable: offsets[0] == 0

    def __getitem__(self, index: int) -> dict[str, Any]:
        pos, local = self.locate(index)
        item = self.datasets[pos][local]
        if not isinstance(item, dict):
            raise TypeError(
                f"MultiSourceDataset expects each corpus to yield a dict (PrecomputedDataset does); "
                f"source {self.source_ids[pos]!r} yielded {type(item).__name__}."
            )
        item[PROVENANCE_KEY] = self.source_ids[pos]
        return item


class MixtureSampler(Sampler):
    """Draw indices so each corpus wins its DECLARED SHARE of the run's steps.

    ``num_repeats`` is read as a **mixture proportion**: source *i* is drawn with probability
    ``num_repeats[i] / sum(num_repeats)``, independent of how many samples it holds. That is the
    step-driven reading — see the module docstring for why the epoch reading cannot apply here.

    Sampling is WITH REPLACEMENT and within-source uniform. With replacement because the run length
    is fixed by ``training.max_steps`` rather than by exhausting a corpus, so "an epoch" is not a
    meaningful unit to preserve; a small heavily-weighted corpus is *supposed* to repeat.

    Deterministic given ``seed`` — the same seed yields the same draw order, so a mixture is
    reproducible and two runs are comparable.
    """

    def __init__(
        self,
        dataset: MultiSourceDataset,
        weights: Sequence[int],
        num_samples: int,
        *,
        seed: int = 0,
    ) -> None:
        weights = list(weights)
        if len(weights) != len(dataset.datasets):
            raise ValueError(
                f"MixtureSampler: {len(weights)} weight(s) for {len(dataset.datasets)} source(s)."
            )
        if any(w <= 0 for w in weights):
            raise ValueError(
                f"MixtureSampler: every num_repeats must be >= 1 (got {weights}). A weight of 0 "
                f"means 'declared but never drawn', which is a config that lies about its own "
                f"training set — delete the source instead."
            )
        if num_samples <= 0:
            raise ValueError(f"MixtureSampler: num_samples must be positive (got {num_samples}).")
        self.dataset = dataset
        self.weights = weights
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        total = float(sum(weights))
        self.probabilities = [w / total for w in weights]

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator()
        g.manual_seed(self.seed)
        probs = torch.tensor(self.probabilities, dtype=torch.double)
        # Which corpus each step draws from...
        picks = torch.multinomial(probs, self.num_samples, replacement=True, generator=g)
        for pos in picks.tolist():
            # ...then uniformly within it.
            local = int(torch.randint(self.dataset.lengths[pos], (1,), generator=g).item())
            yield self.dataset.offsets[pos] + local


@dataclass(frozen=True)
class SourceCensus:
    """One corpus's row in the census: what it declared, and what it actually got."""

    source_id: str
    samples: int
    weight: int
    intended_share: float
    realised_share: float

    @property
    def drift(self) -> float:
        """Realised minus intended, in share points. Near zero is healthy."""
        return self.realised_share - self.intended_share


def census(sampler: MixtureSampler, *, draws: int | None = None) -> list[SourceCensus]:
    """Realise the sampler's draw and account for where the steps actually went.

    Consumes an INDEPENDENT iteration (same seed, so it reports the draw the run will get) rather
    than instrumenting training — a census that only worked while training was running could not be
    read *before* spending on the run, which is the moment it is worth reading.
    """
    ds = sampler.dataset
    limit = sampler.num_samples if draws is None else int(draws)
    counts = [0] * len(ds.datasets)
    seen = 0
    for flat in sampler:
        pos, _ = ds.locate(flat)
        counts[pos] += 1
        seen += 1
        if seen >= limit:
            break
    return [
        SourceCensus(
            source_id=ds.source_ids[pos],
            samples=ds.lengths[pos],
            weight=sampler.weights[pos],
            intended_share=sampler.probabilities[pos],
            realised_share=(counts[pos] / seen if seen else 0.0),
        )
        for pos in range(len(ds.datasets))
    ]


def format_census(rows: Sequence[SourceCensus], *, uniform_tolerance: float = 0.02) -> str:
    """Render the census, and say plainly when the realised draw looks UNIFORM.

    The uniform check is the reason this function exists. A mixture that collapsed to uniform trains
    without error and looks entirely normal in the loss; the only symptom is that every corpus got
    the same share regardless of what it declared. So when the realised shares are all within
    ``uniform_tolerance`` of ``1/N`` while the DECLARED weights are not equal, that is called out
    rather than left for a reader to notice.
    """
    if not rows:
        return "source census: (no sources)"
    width = max(len(r.source_id) for r in rows)
    lines = [
        f"source census - {len(rows)} corpora, num_repeats read as MIXTURE PROPORTION "
        f"(step-driven loop; musubi's epoch reading does not apply)"
    ]
    for r in rows:
        lines.append(
            f"  {r.source_id:<{width}}  samples={r.samples:>6}  num_repeats={r.weight:>3}  "
            f"intended={r.intended_share:6.1%}  realised={r.realised_share:6.1%}  "
            f"drift={r.drift:+6.1%}"
        )
    n = len(rows)
    equal_weights = len({r.weight for r in rows}) == 1
    looks_uniform = all(abs(r.realised_share - 1.0 / n) <= uniform_tolerance for r in rows)
    if looks_uniform and not equal_weights:
        lines.append(
            f"  WARNING: realised draw is UNIFORM (every corpus within {uniform_tolerance:.0%} of "
            f"{1.0 / n:.1%}) while num_repeats are NOT equal - the declared mixture is not the one "
            f"being trained. This is the silent-collapse case; do not spend on this run."
        )
    return "\n".join(lines)
