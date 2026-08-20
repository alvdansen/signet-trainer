"""Multi-source datasets on signet's NATIVE training loop. NOT LANDED — this is the declared gap.

``DataConfig.sources`` (slice A) is honoured by exactly one family: ``wan``, whose runner
(musubi-tuner) consumes the list as a rendered ``[[datasets]]`` array and owns caching end to end.
Every signet-NATIVE family — ``ltx``, ``h3``, ``qwen_edit`` — REFUSES the key at config load, and
this module is the symbol that refusal names.

WHY THE REFUSAL, in the terms the feature itself sets out. ``config/sources.py`` describes a source
as a ``(corpus, geometry, sampling policy, repeat weight, cache identity)`` tuple, and notes that
keeping "sampling policy" separate from its video specialization is what would let an IMAGE family
use the list for corpus balancing — 500 studio stills at ``num_repeats: 1`` beside 40 hero shots at
``num_repeats: 3``. That reasoning is sound and it is still the right first native application. It
is also not the blocker. The blocker is one layer down:

  * **There is no native consumer of a source LIST.** ``data/precomputed.py`` reads ONE
    ``preprocessed_data_root`` and enumerates the precomputed latent/condition directories beneath
    it. Nothing in ``train/loop.py`` or the strategies takes a list of corpora, and nothing carries
    a per-sample provenance tag. A ``sources:`` key accepted today would be read by no one.
  * **``num_repeats`` does not mean on this loop what it means on musubi**, which ``SourceSpec``
    records on the field itself: musubi is EPOCH-driven, so ``num_repeats: 3`` lengthens the run
    threefold; signet's native loop is STEP-driven, so the same 3 must change MIXTURE PROPORTIONS
    at a fixed step budget. That is a real sampler, not a field read — a weighted draw across
    per-source index ranges, with the weights reported in the census so a silently-uniform draw is
    visible.
  * **The video extraction vocabulary is meaningless on two of the three.** ``qwen_edit`` pins F to
    exactly 1 (``validators.validate_qwen_edit_frames``), so "the first N frames" names nothing
    there; only ``extraction: image`` could ever be legal. ``ltx`` and ``h3`` consume PRECOMPUTED
    latents, so clip windowing already happened in the encode pass — an ``extraction`` on a native
    source would describe work the preprocess stage did, not work the loader will do.

Accepting the key under a native family would therefore be "a config nothing honours": it would
load, print, diff cleanly against the previous round, and change nothing about the run. That is the
defect class this schema spends most of its guards on, so the key is refused instead.

WHAT LANDS IT — the three items above, in that order, plus one decision that is not ours: whether
native multi-source belongs in the DATALOADER (a weighted ``ConcatDataset``) or in the PREPROCESS
pass (one precomputed root per source, mixed at encode time). The second is closer to how
``preprocessed_data_root`` already works and costs no loop change; the first is what makes
``num_repeats`` re-weightable without a re-encode. Neither is implied by slice A.

PURE: stdlib only. No ``torch``, no ``modal`` — this module is imported by nothing yet and must
stay free to be imported by the config layer's refusal message without dragging a backend in.
"""

from __future__ import annotations

from typing import Sequence

#: The families whose training path is signet's own loop rather than an external runner. Kept here
#: rather than re-derived from ``ModelConfig.family`` so the refusal in ``config/schema.py`` and the
#: gap named by this module cannot drift apart: a fifth family is native unless it says otherwise.
NATIVE_FAMILIES: tuple[str, ...] = ("ltx", "h3", "qwen_edit", "qwen_image")


def build_native_source_datasets(
    sources: Sequence[object],
    *,
    family: str,
    max_steps: int,
    seed: int = 0,
) -> object:
    """Build a weighted multi-corpus dataset + sampler + census for signet's native loop.

    Lands the DATALOADER half of the gap this module documents: a multi-corpus dataset with
    per-source provenance, a weighted sampler reading ``num_repeats`` as a MIXTURE PROPORTION, and
    a per-source census so a silently-uniform draw is visible. Implementation (and the torch
    import) lives in ``data/multisource_native`` so this module stays stdlib-only at module scope —
    ``config/schema.py:88`` imports ``NATIVE_FAMILIES`` from here.

    STILL OPEN, deliberately, and NOT decided by this function:

    * **Dataloader vs preprocess.** This is the dataloader shape — the one that makes
      ``num_repeats`` re-weightable without a re-encode. The preprocess shape (mix at encode time)
      remains a legitimate alternative and a joint call; see this module's header.
    * **``extraction`` on ltx/h3 still describes PREPROCESS work.** Those families consume
      PRECOMPUTED latents, so clip windowing already happened in the encode pass. This function
      balances corpora; it does NOT make ``extraction: head|uniform|...`` meaningful at load time.
      Honouring the video vocabulary natively is a preprocess-pass change, not a loader one.

    Args:
        sources: the ``SourceSpec`` list; each needs ``id``, ``cache_root`` and ``num_repeats``.
        family: the model family, for error text only — the caller owns the native/runner split.
        max_steps: the run's step budget. The mixture is a share OF THIS, which is what makes the
            step-driven reading of ``num_repeats`` well defined.
        seed: makes the draw reproducible so two runs are comparable.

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
        root = getattr(spec, "cache_root", None)
        repeats = getattr(spec, "num_repeats", None)
        if not sid or root is None or repeats is None:
            raise ValueError(
                f"build_native_source_datasets: source {sid!r} is missing id/cache_root/"
                f"num_repeats. A native corpus is addressed by its OWN cache_root — the single "
                f"data.preprocessed_data_root cannot stand in for one without inventing a cache "
                f"identity nobody wrote."
            )
        ids.append(str(sid))
        weights.append(int(repeats))
        corpora.append(PrecomputedDataset(str(root)))

    dataset = MultiSourceDataset(corpora, ids)
    sampler = MixtureSampler(dataset, weights, num_samples=int(max_steps), seed=seed)
    return dataset, sampler, census(sampler)
