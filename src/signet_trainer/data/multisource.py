"""Multi-source datasets on signet's NATIVE training loop — the TRAIN half, LANDED.

``DataConfig.sources`` is honoured by two consumers with a clean split:

  * ``model.family: wan`` — the musubi-tuner RUNNER consumes the list as a rendered
    ``[[datasets]]`` array and owns caching end to end (slice A, unchanged).
  * every signet-NATIVE family — :func:`resolve_train_corpus` (below) consumes the list at TRAIN
    time as a weighted mixture over per-source PRECOMPUTED roots: a multi-corpus dataset with
    per-sample provenance, a weighted sampler reading ``num_repeats`` as a MIXTURE PROPORTION,
    and a per-source census so a silently-uniform draw is visible.

THE SEMANTIC DIVERGENCE, stated once and carried on the field itself (``SourceSpec.num_repeats``):
musubi is EPOCH-driven, so ``num_repeats: 3`` lengthens the run threefold; signet's native loop is
STEP-driven, so the same 3 changes MIXTURE PROPORTIONS at a fixed step budget and the wall clock
is unmoved. An operator who reads one onto the other is wrong by 3x in either time or data balance.

THE CONSUMPTION BOUNDARY that remains: the native PREPROCESS stage. At train time a native source
is addressed purely by its cache identity (``id``, ``resolve_cache_root``, ``num_repeats``); the
fields that describe how a corpus BECOMES a cache — ``directory``, ``resolution``, ``kind``,
``extraction`` and the per-mode keys — are preprocess-stage vocabulary. Until the per-family
preprocess arms encode per source (``prep/extraction.py`` holds the window/bucket arithmetic,
already transcribed and tested), ``config/schema.py``'s native arm admits only what the train
stage can honour end-to-end today: ``kind: image`` sources over already-encoded caches. The video
vocabulary on a native family is refused THERE, naming this boundary.

PURE at module scope: stdlib only. No ``torch``, no ``modal`` — ``config/schema.py`` imports
``NATIVE_FAMILIES`` from here, so the heavy imports live function-locally (HEAVY tier), exactly as
``data/multisource_native.py``'s own header requires.
"""

from __future__ import annotations

from typing import Any, Sequence

#: The families whose training path is signet's own loop rather than an external runner. Kept here
#: rather than re-derived from ``ModelConfig.family`` so the schema's native arm and this module's
#: consumers cannot drift apart: a fifth family is native unless it says otherwise.
NATIVE_FAMILIES: tuple[str, ...] = ("ltx", "h3", "qwen_edit", "qwen_image")


def build_native_source_datasets(
    sources: Sequence[object],
    *,
    family: str,
    max_steps: int,
    data_root: str,
    seed: int = 0,
    data_sources: dict[str, str] | list[str] | None = None,
    strict: bool = False,
) -> tuple[Any, Any, list[dict[str, Any]]]:
    """Build the weighted multi-corpus (dataset, sampler, census) for signet's native loop.

    Each source becomes its own ``PrecomputedDataset`` rooted at ``resolve_cache_root(data_root)``
    — the declared ``cache_root``, else the derived ``<data_root>/cache/<id>``, the SAME derivation
    the wan renderer uses, so one config vocabulary addresses one cache layout on both paths.
    ``data_sources``/``strict`` are threaded through to every per-source dataset unchanged, so a
    family that trains from a 3-source cache layout (ic_lora, inpaint, a2v, h3) reads the same
    layout under every source root.

    Args:
        sources: the ``SourceSpec`` list; each needs ``id``, ``num_repeats`` and a resolvable
            cache root (``resolve_cache_root``).
        family: the model family, for error text only — the caller owns the native/runner split.
        max_steps: the run's step budget. The mixture is a share OF THIS, which is what makes the
            step-driven reading of ``num_repeats`` well defined.
        data_root: ``DataConfig.preprocessed_data_root`` — the cache PARENT for any source that
            names no ``cache_root`` (the field's documented second role).
        seed: makes the draw reproducible so two runs are comparable.
        data_sources: the per-source directory -> output-key map (strategy-declared), or ``None``
            for ``PrecomputedDataset``'s default video map.
        strict: ``DataConfig.strict_precomputed_pairing``, threaded per source.

    Returns:
        ``(dataset, sampler, census_rows)``.
    """
    from signet_trainer.data.multisource_native import (  # noqa: PLC0415 — HEAVY tier, see docstring
        MixtureSampler,
        MultiSourceDataset,
        census,
    )
    from signet_trainer.data.precomputed import PrecomputedDataset  # noqa: PLC0415

    if not sources:
        raise ValueError(
            f"build_native_source_datasets: no sources offered on family {family!r}."
        )
    ids: list[str] = []
    weights: list[int] = []
    corpora: list[object] = []
    for spec in sources:
        sid = getattr(spec, "id", None)
        repeats = getattr(spec, "num_repeats", None)
        resolve = getattr(spec, "resolve_cache_root", None)
        if not sid or repeats is None or resolve is None:
            raise ValueError(
                f"build_native_source_datasets: source {sid!r} is missing id/num_repeats/"
                f"resolve_cache_root. A native corpus is addressed by its cache identity — the "
                f"single data.preprocessed_data_root cannot stand in for one without inventing a "
                f"cache identity nobody wrote."
            )
        ids.append(str(sid))
        weights.append(int(repeats))
        corpora.append(
            PrecomputedDataset(resolve(data_root), data_sources=data_sources, strict=strict)
        )

    dataset = MultiSourceDataset(corpora, ids)
    sampler = MixtureSampler(dataset, weights, num_samples=int(max_steps), seed=seed)
    return dataset, sampler, census(sampler)


def resolve_train_corpus(
    config: Any,
    *,
    data_sources: dict[str, str] | list[str] | None = None,
    arm: str = "train",
) -> tuple[Any, Any]:
    """THE single train-stage corpus resolver for every native family arm.

    Returns ``(dataset, sampler)``:

    * ``config.data.sources`` ABSENT — one ``PrecomputedDataset`` over
      ``config.data.preprocessed_data_root``, ``sampler=None``. This is the byte-identical path
      every pre-existing config takes; the arm's ``DataLoader`` keeps its seeded shuffle.
    * ``config.data.sources`` DECLARED — the weighted mixture from
      :func:`build_native_source_datasets`, with the per-source census PRINTED before any
      sustained spend, so a silently-uniform draw (every weight 1 doing nothing) is visible in
      the run log rather than discoverable only from the loss.

    The returned sampler goes to ``train_loop(..., sampler=...)`` — the loop's third
    family-agnostic seam. Passing it ``None`` is exactly the pre-existing shuffle path.
    """
    from signet_trainer.data.precomputed import PrecomputedDataset  # noqa: PLC0415

    if config.data.sources is None:
        return (
            PrecomputedDataset(
                config.data.preprocessed_data_root,
                data_sources=data_sources,
                strict=config.data.strict_precomputed_pairing,
            ),
            None,
        )

    dataset, sampler, rows = build_native_source_datasets(
        config.data.sources,
        family=config.model.family,
        max_steps=config.training.max_steps,
        data_root=config.data.preprocessed_data_root,
        seed=config.training.seed,
        data_sources=data_sources,
        strict=config.data.strict_precomputed_pairing,
    )
    print(
        f"[{arm}] multi-source mixture over {len(rows)} corpora (num_repeats = MIXTURE "
        f"proportion on this step-driven loop, NOT musubi's epoch run-length):"
    )
    for row in rows:
        print(f"[{arm}]   {row}")
    return dataset, sampler
