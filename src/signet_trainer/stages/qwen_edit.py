"""The BODIES of the three gated ``qwen_edit`` stages, with every mount and commit a parameter.

``modal/fns.py`` keeps the three ``@app.function`` declarations — the decorator, the Volume mounts,
the secrets and the timeout — and each is now a thin wrapper that builds a :class:`QwenEditRoots`
out of ``WEIGHTS_DIR`` / ``DATASET_DIR`` / ``CHECKPOINTS_DIR`` and calls the matching
``run_qwen_edit_*`` below. The orchestration itself — the manifest walk, the two-phase residency
discipline, the path composition, the arch gate and the loud-failure guards — lives HERE, so it can
be driven off Modal by a local runner with three plain directories and a no-op ``commit``.

⛔ THE MODAL PATH IS BYTE-IDENTICAL IN EFFECT. Every parameter this package added defaults to what
the Modal call already did: ``gate_device="cuda"``, ``quantize_stage_device=None`` (so the
``quantize_qwen_edit`` call is the same call it always was), ``commit``/``reload`` = no-ops that the
wrapper overrides with the real Volume methods. A default that changed Modal behaviour would make
the extraction a rewrite.

Package rule, and it is NOT ``runners/``'s rule: a module here holds the body of a GATED STAGE, with
every mount and every commit as a parameter. ``torch``, the filesystem and heavy FUNCTION-LOCAL
imports are allowed (``runners/__init__.py`` forbids all three, because a runner translation must be
assertable byte-for-byte on CPU). ``modal`` is NOT — nothing here may ``import modal``, ``.spawn(``
or ``.remote(``, which is what lets ``local/`` reach these bodies without the SDK.
``tests/test_stages_package_purity.py`` asserts it over the whole package.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

# The shared helpers these bodies call, imported from their Modal-free homes under the names
# the bodies already used. ``modal/fns.py`` imports the same objects for the H3 stages, so
# there is ONE definition of each and no parameter threading between the two callers.
from signet_trainer.data.source_keys import (
    PRECOMPUTED_SOURCE_OUTPUT_KEYS as _PRECOMPUTED_SOURCE_OUTPUT_KEYS,
)
from signet_trainer.prep.manifest import (
    _h3_manifest_rows,
    _h3_open_reference_image,
    _h3_output_rel,
)

if TYPE_CHECKING:  # pragma: no cover — annotations only; PEP 563 keeps them strings at runtime
    from collections.abc import Callable, Mapping


def _noop() -> None:
    """The off-Modal ``commit`` / ``reload``: there is no Volume, so there is nothing to publish."""


@dataclass(frozen=True)
class QwenEditRoots:
    """The three directory roots that are ``WEIGHTS_DIR`` / ``DATASET_DIR`` / ``CHECKPOINTS_DIR``.

    On Modal these are the Volume mount points (``modal/app.py:72-74``). Off Modal they are plain
    local directories. Frozen because a stage that could re-point a root mid-run is a stage whose
    log no longer says where its bytes went.
    """

    weights: Path
    dataset: Path
    checkpoints: Path


# ==================================================================================================
# The pure helpers the three bodies call. Moved verbatim from ``modal/fns.py``; nothing here ever
# touched ``modal``, and ``fns.py`` imports the two it still names itself back from this module.
# ==================================================================================================


def _qwen_edit_require_backend(*modules: str) -> None:
    """Import each signet-side qwen_edit module by NAME, raising an actionable error on the first gap.

    The cheapest possible failure, run FIRST inside every qwen stage — before the third-party probe,
    before any weight load, before a single image is opened. It exists because family #3 landed as
    several independent slices and the Modal wiring is the one that spends money: a module that has
    not landed yet must abort in the first second of a container, naming itself, rather than surface
    as a ``ModuleNotFoundError`` traceback after a 40 GiB load.

    ``entrypoint._qwen_edit_stage_readiness`` runs the IDENTICAL check LOCALLY, before the dispatch,
    so in practice a gap costs $0 and this copy never fires. It is kept anyway for the reason
    ``modal/app.py``'s ``download_image`` INVARIANT banner states in one sentence: *a passing local
    gate proves nothing about the container's site-packages*. The two are cheap and independent.
    """
    import importlib  # noqa: PLC0415

    for name in modules:
        try:
            importlib.import_module(name)
        except ImportError as exc:
            raise RuntimeError(
                f"[qwen-edit] required module {name!r} is not importable in this container "
                f"({exc}). Family #3's Modal wiring calls into it directly; the stage is aborting "
                f"at its first statement rather than after a weight load. If the module exists "
                f"locally but not here, the image is stale — ``qwen_gpu_image`` copies the package "
                f"with ``add_local_python_source`` and must be rebuilt. If it does not exist yet, "
                f"it is a DECLARED GAP: land it before dispatching this stage."
            ) from exc



def _qwen_edit_cold_path_probe(where: str, *, need_quanto: bool = True) -> str:
    """Verify the third-party closure BEFORE any load and return the one-line version banner (T-03-63).

    No installs (supply-chain discipline): this VERIFIES presence. A missing dependency means
    ``qwen_gpu_image`` must declare it in ``modal/app.py`` and be rebuilt, re-gated by the same
    supply-chain rules ``LTX2_COMMIT_SHA`` / ``DIFFUSERS_SHA`` / ``QWEN_DIFFUSERS_SHA`` carry.

    ``optimum.quanto`` is probed by DEFAULT because the house recipe locks ``qfloat8`` on both the
    transformer and the text encoder — it is not optional equipment on this family. It is a flag
    only so a stage that genuinely never quantizes anything is not aborted on a dependency it does
    not use, which is the mistake ``h3_train`` records for ``wandb``.
    """
    try:
        import diffusers  # noqa: PLC0415
        import peft  # noqa: PLC0415
        import transformers  # noqa: PLC0415
        from PIL import Image as _PILImage  # noqa: PLC0415, F401
    except ImportError as exc:
        raise RuntimeError(
            f"[{where}] cold-path dependency missing ({exc.name!r}). ``qwen_gpu_image`` must carry "
            "diffusers (at the pinned QWEN_DIFFUSERS_SHA) / transformers (at "
            "QWEN_TRANSFORMERS_VERSION) / peft / pillow BEFORE any sustained GPU spend — an "
            "ImportError discovered after the 40.9 GiB transformer load wastes a metered launch. "
            "Fix: add it to qwen_gpu_image in modal/app.py and rebuild (T-03-SC)."
        ) from exc

    quanto_version = "not probed"
    if need_quanto:
        try:
            import optimum.quanto as _quanto  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                f"[{where}] optimum.quanto is missing ({exc.name!r}). The house recipe quantizes "
                "BOTH the transformer and the Qwen2.5-VL text encoder to qfloat8 and "
                "``QwenEditConfig``'s docstring records that this is deliberately NOT a config "
                "knob — so there is no un-quantized fallback to degrade to. ``qwen_gpu_image`` pins "
                "``optimum-quanto==QWEN_OPTIMUM_QUANTO_VERSION``; rebuild it (T-03-SC)."
            ) from exc
        quanto_version = getattr(_quanto, "__version__", "?")

    line = (
        f"[{where}] cold-path imports OK — diffusers={diffusers.__version__} "
        f"transformers={transformers.__version__} peft={peft.__version__} "
        f"optimum-quanto={quanto_version}"
    )
    print(line)
    return line



def _qwen_edit_load_processor(processor_path: str, *, local_files_only: bool = True) -> Any:
    """Load the Qwen2.5-VL PROCESSOR from the mounted weights Volume (Modal-side ONLY).

    The one component ``models/qwen_edit_loader.py`` deliberately does not own: it loads MODELS, and
    a processor is a tokenizer + image processor pair with no weights and no arch to assert. It lives
    here for the same reason ``_h3_load_component`` does — it is mount-and-construct plumbing that
    only a Modal stage needs.

    ``AutoProcessor`` dispatches on the checkpoint's own ``processor_class`` / ``model_type``, so the
    concrete class (``Qwen2_5_VLProcessor``) is READ from the mounted files rather than restated
    here. Restating it would be a re-derived family fact, which ``models/qwen_edit_loader.py`` is the
    single source of.

    ⚠ ``local_files_only=True`` by default, matching ``load_qwen_edit_text_encoder``: a load inside a
    metered container must not silently depend on hub reachability, and the failure a hub round-trip
    produces here is not an exception but egress on the bill.

    The CALLER composes the path (``WEIGHTS_DIR / cfg.model.text_encoder_id``) — D-NOHARDCODE.
    """
    from transformers import AutoProcessor  # noqa: PLC0415

    return AutoProcessor.from_pretrained(processor_path, local_files_only=local_files_only)



def run_qwen_edit_arch_gate(
    checkpoint_path: str,
    *,
    device: str = "cuda",
    dtype: Any = None,
    config_source: str | None = None,
    subfolder: str | None = None,
    text_embed_dim: int | None = None,
    model: Any = None,
    release: bool = False,
) -> tuple[str, Any]:
    """Assert the Qwen-Image-Edit architecture on LIVE weights before the caller spends.

    The family-#3 sibling of ``run_h3_arch_gate``, deliberately the same SHAPE — plain helper, called
    unconditionally and FIRST inside every gated qwen stage, no flag that skips it and none that
    stops after it. A cost line is only truthful if the function it prices always does the same work.

    What it does, in order:

      1. the COLD-PATH IMPORT PROBE, BEFORE any model load (an ImportError discovered after a
         40,861,031,560-byte load wastes a metered launch);
      2. loads (or accepts) the transformer;
      3. PRINTS every arch field as ``name expected X got Y OK/MISMATCH`` — the print is the artifact
         an operator diffs against the measured header read, not a debug aid — then asserts,
         reporting EVERY offending field at once. ``assert_qwen_edit_arch`` owns that behaviour;
      4. surveys the 14-leaf path regex over the live ``named_modules`` and RAISES unless it resolves
         EXACTLY ``60 x 14 = 840`` modules, PER LEAF. Per-leaf and never on the grand total alone:
         a grand total hides a per-leaf ZERO, and on a DUAL-STREAM MMDiT a per-leaf zero has a
         specific shape — the four ``txt_*`` attention projections and the two ``*_mod.1``
         modulation projections, i.e. exactly the six a ported six-leaf LTX intuition drops. That
         adapter would train, converge, and be unloadable by every later round of the chain.

    It deliberately does NOT inject LoRA, does NOT quantize, does NOT run a forward pass and does NOT
    touch the text encoder or the VAE. Every number it checks is IMPORTED from
    ``models/qwen_edit_loader.py`` (which measured them off the real safetensors header) and
    ``config/validators.py`` (the single source of the leaf list and the regex), so nothing here
    re-derives a family fact.

    Args:
        checkpoint_path: the ``.safetensors`` FILE or diffusers DIRECTORY on the mounted weights
            Volume. The CALLER composes it (``WEIGHTS_DIR / cfg.model.model_id``), so this function
            holds no path literal of its own (D-NOHARDCODE).
        device: torch device for the load; ``"cuda"`` Modal-side.
        dtype: component dtype; ``None`` lets the loader resolve bf16 (the stored dtype).
        config_source: REQUIRED on the single-file path — see ``load_qwen_edit_transformer``'s
            docstring for the SD-1.5-config-fetch failure it prevents. Threaded from
            ``cfg.model.pipeline_root_id`` by the caller.
        subfolder: passed through to diffusers when ``config_source`` names a pipeline root.
        text_embed_dim: ``cfg.qwen_edit.text_embed_dim``, forwarded to ``assert_qwen_edit_arch`` so
            the config's [UNVERIFIED] 3584 is CHECKED against the live ``txt_in`` rather than
            believed. This is the single most valuable thing the gate does for this family: the
            config field's own description says the number is carried as a declared assumption and
            that the weight-loading pass must assert it.
        model: an ALREADY-LOADED transformer. Pass it and the gate costs nothing beyond the probe —
            how ``qwen_edit_train`` avoids paying for a second 40.9 GiB load.
        release: drop the gate's OWN reference before returning, so the transformer never coexists
            with the Qwen2.5-VL encoder loaded next. ``qwen_edit_preprocess`` needs this;
            ``qwen_edit_train`` does not (it trains the very model the gate just proved).

    Returns:
        ``(summary_line, model)`` — a one-line summary in ``run_h3_arch_gate``'s style, plus the
        proved model, or ``None`` in its place when ``release=True``.
    """
    # ── (0) the signet-side modules this gate calls into, named before anything is loaded ─────────
    _qwen_edit_require_backend("signet_trainer.models.qwen_edit_loader")

    # ── (1) COLD-PATH IMPORT PROBE — before ANY model load ────────────────────────────────────────
    # ``need_quanto`` is True: every caller of this gate goes on to quantize, and finding the qfloat8
    # backend missing AFTER the load is the exact waste the probe exists to prevent.
    _qwen_edit_cold_path_probe("qwen-edit-arch-gate")

    import gc  # noqa: PLC0415

    import torch  # noqa: PLC0415

    from signet_trainer.models.qwen_edit_loader import (  # noqa: PLC0415
        EXPECTED_QWEN_EDIT_LORA_MODULE_COUNT,
        assert_qwen_edit_arch,
        assert_qwen_edit_targets,
        expected_qwen_edit_arch,
        load_qwen_edit_transformer,
        summarize_qwen_edit_transformer,
    )

    if model is not None and release:
        raise ValueError(
            "[qwen-edit-arch-gate] release=True is only valid for a model the gate LOADED itself: "
            "it can drop only its OWN reference, and loader-owned CUDA storage is freed just when "
            "the LAST reference goes away. A caller-supplied model must be released by that caller."
        )

    # ── (2) the load — the caller's model when given, so the run pays for exactly one ────────────
    if model is not None:
        transformer = model
    else:
        transformer = load_qwen_edit_transformer(
            checkpoint_path,
            device=device,
            dtype=dtype,
            config_source=config_source,
            subfolder=subfolder,
        )
        allocated = torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        print(
            f"[qwen-edit-arch-gate] loaded the Qwen-Image-Edit transformer from {checkpoint_path} "
            f"— cuda allocated={allocated:.2f} GiB (the checkpoint on disk is 40,861,031,560 B / "
            f"~38.1 GiB across 1,934 bf16 tensors)."
        )

    # ── (3) every arch field: PRINT, then assert ─────────────────────────────────────────────────
    summary = summarize_qwen_edit_transformer(transformer)
    printable: dict[str, Any] = dict(expected_qwen_edit_arch())
    # The four LIVE facts summarize_* adds on top of the config fields. Named here only so the print
    # covers them too; ``assert_qwen_edit_arch`` is what actually checks them (and knows their
    # expected values), so no expectation is restated on this side.
    for live_field in ("live_transformer_blocks", "img_in_shape", "txt_in_shape", "proj_out_shape"):
        printable.setdefault(live_field, "(see assert_qwen_edit_arch)")
    for field, want in printable.items():
        got = summary.get(field)
        if got is None:
            verdict = "SKIPPED (probe returned None)"
        elif isinstance(want, str):
            verdict = "(live)"
        else:
            comparable = tuple(got) if isinstance(want, tuple) else got
            verdict = "OK" if comparable == want else "*** MISMATCH ***"
        print(f"[qwen-edit-arch-gate]   {field:<26} expected {want!s:<20} got {got!s:<20} {verdict}")
    # Raises naming EVERY offending field, including the config's declared text_embed_dim when the
    # caller supplied it. Not stopping at the first mismatch is the enochiatron lesson h3 records.
    assert_qwen_edit_arch(summary, config_text_embed_dim=text_embed_dim)

    # ── (4) the LoRA target survey over the LIVE named_modules — per leaf, never a grand total ────
    survey = assert_qwen_edit_targets(transformer)
    for leaf, count in survey["per_leaf"].items():
        print(f"[qwen-edit-arch-gate]   {leaf:<20} matched={int(count):<4}")
    print(
        f"[qwen-edit-arch-gate] LoRA targets OK — total={int(survey['total'])} "
        f"(expected {EXPECTED_QWEN_EDIT_LORA_MODULE_COUNT}), collateral={int(survey['collateral'])}. "
        "The 240 attn.norm_{q,k,added_q,added_k} RMSNorms are [128]-shaped and match none of the "
        "fourteen leaves — they are NOT targets and their absence here is the correct result."
    )

    line = (
        f"[qwen-edit-arch-gate] OK — blocks={summary.get('live_transformer_blocks')} "
        f"in_ch={summary.get('in_channels')} patch={summary.get('patch_size')} "
        f"joint_dim={summary.get('joint_attention_dim')} "
        f"heads={summary.get('num_attention_heads')}x{summary.get('attention_head_dim')} "
        f"guidance_embeds={summary.get('guidance_embeds')} img_in={summary.get('img_in_shape')} "
        f"txt_in={summary.get('txt_in_shape')} proj_out={summary.get('proj_out_shape')} "
        f"lora_targets={int(survey['total'])}/{EXPECTED_QWEN_EDIT_LORA_MODULE_COUNT}"
    )
    print(line)

    if release:
        # The gate's own reference is the LAST one only because ``model`` was None (asserted above),
        # so dropping it here is what actually frees the weights — ``Module.to("cpu")`` would not.
        del transformer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print(
                "[qwen-edit-arch-gate] released the gated transformer (two-phase VRAM discipline) "
                f"— cuda allocated={torch.cuda.memory_allocated() / 2**30:.2f} GiB. The Qwen2.5-VL "
                "encoder is loaded ONLY after this point."
            )
        return line, None

    return line, transformer



def _qwen_edit_blank_source(fill: str, area_px: int) -> Any:
    """A synthetic blank slot image, sized to ``area_px``'s own square canvas.

    ``qwen_edit_blank_image(fill, width, height)`` renders it; the square canvas is derived from the
    area budget so ``prepare_qwen_edit_image`` snaps it to the same grid a real image of that budget
    lands on, and never triggers the non-square orientation warning for a picture that has no
    orientation to preserve.
    """
    import math  # noqa: PLC0415

    from signet_trainer.prep.qwen_edit_encode import qwen_edit_blank_image  # noqa: PLC0415

    edge = int(math.isqrt(int(area_px)))
    return qwen_edit_blank_image(fill, edge, edge)



def _qwen_edit_text_cache_hit(output_root: Any, rel: Any, cache_key: str) -> bool:
    """Is a CURRENT ``qwen_edit_conditions/`` payload already on disk for this rel + key?

    The re-encode skip, and the reason ``write_qwen_edit_precomputed`` tolerates a partial write. It
    is a HIT only when the file loads AND ``qwen_edit_text_cache_is_current`` agrees — a stale
    payload (different caption, different control identity, different budget, different encoder) is a
    MISS, which is exactly the chained-edit workflow's hazard: overwriting a control image in place
    is the normal operation on this family, and ``control_cache_key_mode: content`` is what makes the
    key notice.

    A load failure is a MISS, never an error: a truncated or half-written cache file must be
    re-encoded, not raised on, and PHASE A is the cheapest place to absorb that.
    """
    from pathlib import Path  # noqa: PLC0415

    import torch  # noqa: PLC0415

    from signet_trainer.prep.qwen_edit_encode import (  # noqa: PLC0415
        QWEN_EDIT_CONDITIONS_DIR,
        qwen_edit_text_cache_is_current,
    )

    path = Path(output_root) / QWEN_EDIT_CONDITIONS_DIR / Path(rel)
    if not path.is_file():
        return False
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001 — a corrupt cache file is a MISS, not a failed run
        return False
    return bool(qwen_edit_text_cache_is_current(payload, cache_key))



def _qwen_edit_output_rel(media_path: str) -> Any:
    """Manifest media path -> the rel path naming this sample's three cached outputs.

    Delegates to ``_h3_output_rel``: signet manifests carry ``media_path`` RELATIVE to the manifest's
    parent (``data/dataset_file.py``'s writer shape) and ``PrecomputedDataset`` pairs sources by that
    same relative path, so the derivation is family-AGNOSTIC and re-implementing it per family is how
    the two drift. The divergence does not raise — a mismatched rel simply drops the sample from the
    index — which is exactly why it is one shared helper.
    """
    return _h3_output_rel(media_path)


def _qwen_edit_adapter_is_live(model: Any) -> tuple[int, int]:
    """Count the adapter's ``lora_B`` tensors and how many are NON-ZERO. The cheap render floor.

    §8's convergence check is a base-vs-LoRA comparison — *"if the sample is essentially the base
    render, it isn't converging"* — and the degenerate case of that is an adapter which cannot move
    the model at all. PEFT initialises every ``lora_B`` to ZERO precisely so an injected-but-untrained
    adapter is the identity, so a band member whose weights never loaded (a wrong directory, a
    silently-empty ``set_peft_model_state_dict``) renders pixel-identical to the base column under a
    checkpoint's label: a grid that reports "not converging" for a checkpoint that was never
    consulted.

    ⚠ WHAT THIS DOES AND DOES NOT PROVE. It reads WEIGHTS, not outputs: a non-zero ``lora_B`` means
    the adapter is not the identity by construction, NOT that it changes this render's pixels
    perceptibly. H3's ``h3_adapter_delta`` measures the stronger property (max|delta velocity| across
    a real forward) and this is deliberately not that — the qwen forward needs a packed batch out of
    the training cache, which a render has no reason to mount. The strong floor stays H3's; this one
    is free, runs on the model already in memory, and catches the failure that actually happens.

    Returns:
        ``(lora_b_tensors, non_zero_tensors)`` — printed by the caller, so the number is in the
        container log whether or not anybody looks at the grid.
    """
    import torch  # noqa: PLC0415

    total = 0
    live = 0
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" not in name:
                continue
            total += 1
            if bool(torch.any(param != 0)):
                live += 1
    return total, live


# ==================================================================================================
# The three stage bodies. Each is the body ``modal/fns.py`` used to inline, moved verbatim
# except for the mount/commit/device parameters named in each docstring's OFF-MODAL SEAM note;
# ``tests/test_qwen_edit_stage_extraction.py`` proves that claim against the base revision's AST.
# ==================================================================================================


def run_qwen_edit_preprocess(
    *,
    roots: QwenEditRoots,
    metadata_path: str,
    output_dir: str,
    control_dirs: tuple[str, ...],
    control_slots: int,
    blank_slots: tuple[int, ...],
    blank_slot_fill: str,
    control_area_px: int,
    condition_area_px: int,
    control_cache_key_mode: str,
    cache_text_embeddings: bool,
    text_embed_dim: int,
    target_width: int,
    target_height: int,
    model_id: str,
    vae_id: str,
    text_encoder_id: str,
    pipeline_root_id: str | None,
    commit: Callable[[], None] = _noop,
    gate_device: str = "cuda",
) -> str:
    """Stage 1 (qwen_edit) — the signet-NATIVE Qwen-Image-Edit pre-encode, cached to the dataset Volume.

    The thin gated wrapper around ``prep/qwen_edit_encode.py``, which owns every encode decision and
    every parity citation. This function owns only what a Modal stage can own: the manifest walk, the
    two-phase residency discipline, the loud-failure guard and the commit.

    EVERY parameter is REQUIRED with no default — the ``h3_preprocess`` contract, for the same
    reason: with no defaults a threading gap is a ``TypeError`` at dispatch, before a container is
    even allocated, instead of a silent wrong default inside a paid one. ``entrypoint.
    _qwen_edit_encode_params`` supplies all of them from the validated config, and never a
    ``SignetConfig`` object nor a path into ``configs/`` (that dir is not in the image).

    Body order is strict:

      0. ``_qwen_edit_require_backend`` — the signet-side modules, named before anything loads;
      1. ``run_qwen_edit_arch_gate`` with ``release=True`` — UNCONDITIONAL, before a single image is
         opened, and it frees the transformer before the text encoder is loaded. It carries its own
         cold-path probe, so a missing dependency or a mismatched architecture aborts at the cheapest
         possible point. No flag skips it and none stops after it;
      2. PHASE A — load the Qwen2.5-VL processor + text encoder (vision tower ASSERTED present),
         quantize to qfloat8, and write ``qwen_edit_conditions/``. The VISION half is not optional:
         the pipeline passes ``pixel_values`` + ``image_grid_thw`` and a plain text LLM in this slot
         fails with ``mat1 and mat2 shapes cannot be multiplied (5376x1280 and 3840x1280)`` — a real
         failure this house already hit and fixed;
      3. ``free_qwen_edit_text_encoder`` + the caller-side reference drop, printing the freed delta;
      4. PHASE B — load the VAE and write ``qwen_edit_latents/`` + ``qwen_edit_control_latents/``;
      5. ``assert_qwen_edit_cache_complete`` — the LOUD-FAILURE guard. A source that produced zero
         files, or a rel path present under one source and absent under another, RAISES. It has to:
         ``PrecomputedDataset`` pairs by rel path and a missing file silently drops the whole sample
         from the index rather than raising;
      6. ``dataset_vol.commit()`` — commit-or-vanish (Pitfall 3), non-negotiable.

    ⚠ THE SAME CONTROL IMAGE IS PREPARED TWICE, FROM THE SOURCE, AT TWO DIFFERENT BUDGETS —
    ``condition_area_px`` (384², the Qwen2.5-VL channel) and ``control_area_px`` (1024², the VAE
    channel). That is not redundancy and it is the easiest thing to get wrong on this family;
    ``prepare_qwen_edit_image`` RAISES on an attempt to re-fit an already-prepared image at the other
    budget, which is what makes the mistake impossible rather than merely documented.

    ⚠ ORIENTATION is already ruled and this stage inherits the ruling: signet is DIFFUSERS-CORRECT
    (``ratio = W/H``), where ai-toolkit computes ``H/W`` and transposes every non-square control. The
    two agree exactly on SQUARE sources, so a non-square corpus is the first place the choice is
    observable — ``prepare_qwen_edit_image`` logs it at WARNING per image for exactly that reason.
    Adapters trained under the two are not numerically interchangeable on non-square controls.
    ⚙ OFF-MODAL SEAM. ``roots`` replaces the three Volume mount constants; ``commit`` is
    ``dataset_vol.commit`` on Modal and a no-op locally (off Modal a written file IS the durable
    artifact — there is no publish step to skip). The manifest helpers are IMPORTED, from
    ``prep/manifest.py``, not threaded: one definition, both callers. ``gate_device`` is
    ``"cuda"`` on Modal; ``"cpu"``
    keeps the gate's ~38.1 GiB bf16 load off a shared card, and costs nothing else because the gate
    runs no forward pass.
    """
    _qwen_edit_require_backend(
        "signet_trainer.models.qwen_edit_loader",
        "signet_trainer.prep.qwen_edit_encode",
    )

    import gc  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    import torch  # noqa: PLC0415

    from signet_trainer.conditioning.qwen_edit_geometry import (  # noqa: PLC0415
        qwen_edit_area_budget_size,
        qwen_edit_rows_of,
    )
    from signet_trainer.models.qwen_edit_loader import (  # noqa: PLC0415
        assert_qwen_edit_text_encoder_vision,
        load_qwen_edit_text_encoder,
        load_qwen_edit_vae,
        quantize_qwen_edit,
    )
    from signet_trainer.prep.qwen_edit_encode import (  # noqa: PLC0415
        QWEN_EDIT_CONDITIONS_DIR,
        QWEN_EDIT_TEXT_PAYLOAD_VERSION,
        assert_qwen_edit_cache_complete,
        encode_qwen_edit_control_latents,
        encode_qwen_edit_target_latents,
        encode_qwen_edit_text_conditions,
        free_qwen_edit_text_encoder,
        prepare_qwen_edit_image,
        qwen_edit_control_identity,
        qwen_edit_text_cache_key,
        qwen_edit_vae_latent_stats,
        resolve_qwen_edit_control_sources,
        write_qwen_edit_precomputed,
    )

    # ── (1) THE ARCH GATE — unconditional, first, and it releases the transformer before the
    # Qwen2.5-VL encoder is loaded below (they must not coexist).
    gate_line, _gated = run_qwen_edit_arch_gate(
        str(roots.weights / model_id),
        device=gate_device,
        config_source=str(roots.weights / pipeline_root_id) if pipeline_root_id else None,
        text_embed_dim=text_embed_dim,
        release=True,
    )
    print(f"[qwen_edit_preprocess] arch gate passed -> {gate_line}")

    rows = _h3_manifest_rows(metadata_path)
    data_root = Path(metadata_path).parent
    output_root = Path(output_dir)
    # The geometry this stage actually PRODUCES, reported straight out of the Modal log so the cache
    # it writes is auditable without re-deriving anything. Deliberately NOT ``qwen_edit_packed_
    # layout``: that function prices the TRAINING sequence (it needs ``prompt_tokens_estimate``, a
    # number this stage does not receive and would have to fake), and the dry-run gate already
    # printed it. What an ENCODER can honestly report is the row count each of its two channels
    # yields, and the two budgets are different numbers on purpose — conflating them is the family's
    # easiest mistake.
    # ⛔ THE TARGET'S BUDGET IS ITS OWN PIXEL AREA, not ``control_area_px``. The target is the image
    # being generated and its size is the training canvas; fitting it to the CONTROL budget would
    # silently re-size the thing the loss is computed against whenever the two differ (they coincide
    # only at the shipped square 1024x1024). Passing its own area makes ``prepare_qwen_edit_image``
    # a pure /32 snap, which is what the canvas already satisfies.
    target_area_px = int(target_width) * int(target_height)
    target_rows = qwen_edit_rows_of(
        *qwen_edit_area_budget_size(target_width, target_height, target_area_px)
    )
    print(
        f"[qwen_edit_preprocess] {len(rows)} sample(s); target {target_width}x{target_height} "
        f"({target_area_px} px) -> {target_rows} packed row(s); {control_slots} control slot(s) "
        f"from {list(control_dirs)} (blank: {list(blank_slots) or 'none'}, fill "
        f"{blank_slot_fill!r}). Each control image is prepared TWICE, FROM THE SOURCE, at two "
        f"different budgets — {control_area_px} px for the VAE channel and {condition_area_px} px "
        f"for the Qwen2.5-VL channel. Per-slot row counts follow each SOURCE image's own aspect and "
        f"are therefore reported by the encoder, not predicted here."
    )

    # ── PHASE A — text conditions. The processor + encoder have the card essentially to themselves.
    #
    # ⛔ The PROCESSOR comes from the PIPELINE ROOT, the encoder from the text_encoder partition.
    # They are different directories and conflating them is a measured failure, not a theoretical
    # one: a Qwen-Image-Edit-2511 snapshot writes preprocessor_config.json into `processor/`, so
    # AutoProcessor.from_pretrained(WEIGHTS_DIR / text_encoder_id) dies with
    #   OSError: Can't load image processor for '/weights/qwen-image-edit-2511/text_encoder'
    # AFTER the 38 GiB arch-gate load has already been paid for. The root is required rather than
    # guessed-with-a-fallback because a silent fallback is how the wrong processor gets used: the
    # image-preprocessing config decides the control image's pixel budget and grid, and a mismatched
    # one produces a plausible tensor of the wrong shape rather than an error.
    if not pipeline_root_id:
        raise RuntimeError(
            "[qwen_edit_preprocess] model.pipeline_root_id is unset. The Qwen2.5-VL PROCESSOR is a "
            "pipeline-root component — a Qwen-Image-Edit-2511 snapshot puts preprocessor_config.json "
            "in <root>/processor/, not in <root>/text_encoder/ — so it cannot be composed from "
            "model.text_encoder_id. Add the root to your config's `model:` block, e.g.\n"
            "    pipeline_root_id: qwen-image-edit-2511"
        )
    # ...and specifically the root's ``processor/`` SUBFOLDER, not the root itself. Measured, both
    # ways round, on live A100 runs:
    #   <root>/text_encoder  -> OSError: Can't load image processor ... no preprocessor_config.json
    #   <root>               -> ValueError: Unrecognized model ... (transformers then prints all
    #                           ~400 known model types). The root holds diffusers'
    #                           ``model_index.json``, which is a PIPELINE index and carries no
    #                           ``model_type``, so AutoProcessor has nothing to dispatch on.
    #   <root>/processor     -> correct: preprocessor_config.json + tokenizer.json + vocab.json +
    #                           tokenizer_config.json + special_tokens_map.json, i.e. a complete
    #                           processor directory.
    # Composed here rather than stored as its own config field: it is a fixed property of the
    # diffusers snapshot layout, not an operator choice, and a field would invite it to disagree
    # with the root it must live under.
    processor = _qwen_edit_load_processor(str(roots.weights / pipeline_root_id / "processor"))
    text_encoder = load_qwen_edit_text_encoder(str(roots.weights / text_encoder_id), device="cuda")
    print(assert_qwen_edit_text_encoder_vision(text_encoder, what="the Qwen2.5-VL text encoder"))
    quantize_qwen_edit(text_encoder, what="the Qwen2.5-VL text encoder")

    # Resolved ONCE per sample and reused in PHASE B: the slot plan is a pure function of the stem
    # and the configured directories, and resolving it twice invites the two phases to disagree about
    # which file filled slot i — the positional-identity failure this family's resolver exists to
    # refuse.
    # ⛔ control_dirs are MANIFEST-RELATIVE, exactly like ``row["media_path"]``, and are resolved
    # against ``data_root`` here — ``resolve_qwen_edit_control_sources`` takes directories as given
    # and does no joining of its own. Anchoring them to the manifest rather than to the process CWD
    # is what makes a config portable between the local dry-run and the container, where CWD is
    # ``/root`` and a bare ``refs_a`` resolves to ``/root/refs_a`` and is simply absent. An ABSOLUTE
    # entry is honoured unchanged, so a corpus whose controls live outside the manifest's tree stays
    # expressible.
    resolved_control_dirs = tuple(
        str(entry) if Path(str(entry)).is_absolute() else str(data_root / str(entry))
        for entry in control_dirs
    )
    print(
        f"[qwen_edit_preprocess] control dirs resolved against {data_root}: "
        f"{list(control_dirs)} -> {list(resolved_control_dirs)}"
    )

    plans: list[dict] = []
    for index, row in enumerate(rows):
        media_path = str(row["media_path"])
        stem = Path(media_path).stem
        slots = resolve_qwen_edit_control_sources(
            stem,
            resolved_control_dirs,
            control_slots=control_slots,
            blank_slot_fill=blank_slot_fill,
            blank_slots=blank_slots,
        )
        plans.append(
            {
                "row": row,
                "index": index,
                "media_path": media_path,
                "stem": stem,
                "rel": _qwen_edit_output_rel(media_path),
                "slots": slots,
                "caption": str(row.get("caption", "")),
            }
        )

    text_written = 0
    for plan in plans:
        # The VL channel: every slot's image at ``condition_area_px``, prepared FROM THE SOURCE.
        condition_images = [
            prepare_qwen_edit_image(
                _h3_open_reference_image(slot.path)
                if not slot.blank
                else _qwen_edit_blank_source(slot.fill or blank_slot_fill, condition_area_px),
                condition_area_px,
                blank=slot.blank,
                fill=slot.fill,
            ).image
            for slot in plan["slots"]
        ]
        cache_key = qwen_edit_text_cache_key(
            caption=plan["caption"],
            controls=[
                qwen_edit_control_identity(slot.path, mode=control_cache_key_mode)
                if not slot.blank
                else f"blank:{slot.fill or blank_slot_fill}"
                for slot in plan["slots"]
            ],
            condition_area_px=condition_area_px,
            text_encoder_id=text_encoder_id,
        )
        if cache_text_embeddings and _qwen_edit_text_cache_hit(output_root, plan["rel"], cache_key):
            continue
        text_payload = encode_qwen_edit_text_conditions(
            text_encoder,
            processor,
            plan["caption"],
            condition_images,
            cache_key=cache_key,
        )
        write_qwen_edit_precomputed(output_root, plan["rel"], text=text_payload)
        text_written += 1
    print(
        f"[qwen_edit_preprocess] PHASE A done — wrote {text_written} of {len(plans)} "
        f"{QWEN_EDIT_CONDITIONS_DIR}/ payload(s) at text payload version "
        f"{QWEN_EDIT_TEXT_PAYLOAD_VERSION}, TWO Qwen2.5-VL embeddings each (the caption, and the "
        f"EMPTY caption with the same picture blocks — what caption dropout substitutes) "
        f"({len(plans) - text_written} already current at their cache key)."
    )

    # ── (3) two-phase VRAM discipline. The helper moves-to-CPU + collects + empties the cache, and
    # the CALLER must ALSO drop its own references: loader-owned CUDA storage frees only when the
    # LAST reference goes away.
    free_qwen_edit_text_encoder(text_encoder, processor)
    del text_encoder, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(
            "[qwen_edit_preprocess] freed the Qwen2.5-VL encoder — cuda allocated="
            f"{torch.cuda.memory_allocated() / 2**30:.2f} GiB. The VAE is loaded only now."
        )

    # ── PHASE B — target + control latents. float32 for the VAE, matching the H3 stage's choice.
    vae = load_qwen_edit_vae(str(roots.weights / vae_id), device="cuda", dtype=torch.float32)
    latents_mean, latents_std = qwen_edit_vae_latent_stats(vae)

    for plan in plans:
        target_prepared = prepare_qwen_edit_image(
            _h3_open_reference_image(data_root / plan["media_path"]), target_area_px
        )
        target_payload = encode_qwen_edit_target_latents(
            vae, target_prepared, latents_mean, latents_std, stem=plan["stem"]
        )
        # The VAE channel: the SAME slot files, prepared again FROM THE SOURCE at the OTHER budget.
        control_prepared = [
            prepare_qwen_edit_image(
                _h3_open_reference_image(slot.path)
                if not slot.blank
                else _qwen_edit_blank_source(slot.fill or blank_slot_fill, control_area_px),
                control_area_px,
                blank=slot.blank,
                fill=slot.fill,
            )
            for slot in plan["slots"]
        ]
        control_payload = encode_qwen_edit_control_latents(
            vae,
            plan["slots"],
            control_prepared,
            latents_mean,
            latents_std,
            stem=plan["stem"],
            control_slots=control_slots,
        )
        write_qwen_edit_precomputed(
            output_root, plan["rel"], target=target_payload, controls=control_payload
        )
    print(f"[qwen_edit_preprocess] PHASE B done — {len(plans)} target + control payload(s).")

    # ── (5) the LOUD-FAILURE guard: a source that produced zero files, or a rel present under one
    # source and absent under another, RAISES. PrecomputedDataset would otherwise drop the sample.
    census = assert_qwen_edit_cache_complete(
        output_root, [str(plan["rel"]) for plan in plans]
    )

    # ── (6) commit-or-vanish (Pitfall 3) ─────────────────────────────────────────────────────────
    commit()
    summary = (
        f"[qwen_edit_preprocess] done — {census} committed to the dataset Volume under "
        f"{output_dir} ('done' is the file on the Volume, not a log line)."
    )
    print(summary)
    return summary


def run_qwen_edit_train(
    config: Any,
    *,
    roots: QwenEditRoots,
    checkpoints_vol: Any = None,
    commit: Callable[[], None] = _noop,
    gate_device: str = "cuda",
    quantize_stage_device: str | None = None,
) -> None:
    """Stage 2 (qwen_edit) — the gated Qwen-Image-Edit chained-edit LoRA training run.

    The cadence is REUSED, not forked: ``train/loop.py``'s resume -> accumulate -> clip -> save ->
    commit -> callback -> commit is model-agnostic and is threaded here through its ``step_fn`` /
    ``collate_fn`` seam. Only the FORWARD is Qwen's, and this function does not even own that —
    ``train/family_hooks.build_loop_hooks("qwen_edit", ...)`` resolves both arguments from one table,
    so the family seam has ONE name rather than an inline closure per stage.

    Body order:

      0. ``_qwen_edit_require_backend`` — the signet-side modules, named before anything loads;
      1. the cold-path third-party probe (T-03-63);
      2. ``load_config_from_text(config_yaml)`` — the recipe crosses BY VALUE as YAML text, never a
         path (``configs/`` is not in the image). Re-validating in-container is the T-03-63
         convention and it re-fires the frame law, the rank/alpha lock, the LoRA-coverage check and
         the packed-row budget inside the paid container too;
      3. ``run_qwen_edit_arch_gate`` — the SHARED helper ``qwen_edit_preprocess`` calls, not a second
         copy. It aborts on any arch mismatch and on anything but 840 targets across all fourteen
         leaves, BEFORE any training spend. It is handed no ``model=``, so it LOADS one and RETURNS
         it — the run pays for exactly one load, never two;
      4. ``quantize_qwen_edit`` — qfloat8, on the un-wrapped transformer, BEFORE ``inject_lora``. The
         order is load-bearing in both directions: quantizing after the PEFT wrap would walk the
         adapter's own Linears (``quantize_qwen_edit`` refuses a wrapped module for exactly that
         reason), and injecting before quantizing would leave the adapter's ``lora_A``/``lora_B``
         quantized alongside the frozen base — they must stay bf16 and trainable;
      5. ``build_lora_config`` + ``inject_lora`` (GC before ``get_peft_model``, TRAIN-06);
      6. ``build_loop_hooks`` + ``build_optimizer`` + ``train_loop``;
      7. ``checkpoints_vol.commit()`` — commit-or-vanish.

    ⛔ NO autocast anywhere on this path. ``train/qwen_edit_step.QWEN_EDIT_AUTOCAST`` is ``False`` and
    the step calls the transformer BARE. The weights are qfloat8 with their own dequantization
    behaviour; an ``autocast("cuda", bf16)`` wrapper on top of that is a second precision policy
    fighting the first, silently and at the correct shape.

    ⛔ The offloader stays INERT (``offload.blocks_to_swap: 0`` in the shipped config, and
    ``BlockSwapOffloader`` early-returns to zero hooks at 0). Reaching for it here would be reaching
    past an UNMEASURED residency boundary: ``qwen_edit.max_packed_rows`` defaults to 0 —
    ceiling DISABLED — precisely because no OOM boundary has been measured for this model on any card
    in this program, and a swap policy tuned against a number nobody measured is not a safety
    feature.

    ``training.init_adapter_path`` is the CHAIN. When it is set the config layer additionally
    requires the resolved targets to be BYTE-EQUAL to the family default, because a warm start is the
    one operation where "covers all fourteen" is not enough — a superset warm-starts its extra
    modules from nothing. ``should_warm_start`` then applies it at COLD START only (no in-dir
    checkpoint), with a FRESH optimizer at step 0.
    ⚙ OFF-MODAL SEAM. ``config`` arrives ALREADY LOADED: ``load_config_from_text`` and the
    ``model.family`` assert stay in the Modal wrapper, because "the recipe crossed by value and is
    re-validated in-container" is a property of the Modal boundary and not of this body. ``roots``
    replaces the mount constants, the source -> output-key registry is imported from
    ``data/source_keys.py`` rather than threaded, ``checkpoints_vol`` goes straight to ``train_loop`` and is ``None`` off Modal (``train/loop.py``'s
    documented off-Modal case), and ``commit`` is ``checkpoints_vol.commit``. ``gate_device`` moves
    ONLY the arch gate's load; ``QwenEditStrategy`` keeps ``device`` so ``--gate-on-cpu`` can never
    train on the host. ``quantize_stage_device`` is None on Modal, which makes the
    ``quantize_qwen_edit`` call byte-identical to the one this stage always made.
    """
    # ``conditioning.qwen_edit_packing`` is named FIRST among the gaps this stage can hit: the
    # cached payload is a ``[C, F, H, W]`` latent, and ``QwenEditStrategy`` REFUSES a latent-form
    # payload when ``pack_fn`` is None rather than transcribing the 2x2 pack a second time. Naming
    # the module here turns that into a one-line abort at second zero instead of a strategy raise
    # after the transformer is resident.
    # ``prep.qwen_edit_encode`` joined the list when this stage started reading the text payload's
    # VERSION: it is named here rather than left to the in-function import below for the same reason
    # ``qwen_edit_packing`` is — one line at second zero beats a ModuleNotFoundError after the load.
    _qwen_edit_require_backend(
        "signet_trainer.models.qwen_edit_loader",
        "signet_trainer.train.qwen_edit_step",
        "signet_trainer.train.family_hooks",
        "signet_trainer.conditioning.qwen_edit_packing",
        "signet_trainer.prep.qwen_edit_encode",
    )

    # ── (1) COLD-PATH IMPORT PROBE — before ANY model load (T-03-63) ──────────────────────────────
    # ⚠ ``wandb`` is deliberately NOT probed and NOT imported, the ``h3_train`` reasoning verbatim:
    # ``qwen_gpu_image`` does not declare it and ``train/loop.py`` never calls it, so probing it
    # would abort EVERY qwen run on a dependency nothing uses. The secret is still injected by name
    # so a future logging leg needs no decorator change.
    _qwen_edit_cold_path_probe("qwen_edit_train")

    import gc  # noqa: PLC0415

    import torch  # noqa: PLC0415

    from signet_trainer.conditioning.qwen_edit import (  # noqa: PLC0415
        QWEN_EDIT_DATA_SOURCES,
        QwenEditStrategy,
    )
    from signet_trainer.conditioning.qwen_edit_packing import (  # noqa: PLC0415
        qwen_edit_image_rows,
    )
    from signet_trainer.data.precomputed import PrecomputedDataset  # noqa: PLC0415
    from signet_trainer.lora.peft import build_lora_config, inject_lora  # noqa: PLC0415
    from signet_trainer.models.qwen_edit_loader import quantize_qwen_edit  # noqa: PLC0415
    from signet_trainer.train.checkpoint import CheckpointManager  # noqa: PLC0415
    from signet_trainer.train.family_hooks import build_loop_hooks  # noqa: PLC0415
    from signet_trainer.train.flow_match import FlowMatchingSchedule  # noqa: PLC0415
    from signet_trainer.train.loop import (  # noqa: PLC0415
        build_optimizer,
        build_scheduler,
        should_warm_start,
        train_loop,
    )


    device = "cuda"
    torch_dtype = torch.bfloat16 if config.training.mixed_precision == "bf16" else torch.float32

    # The dataset reads its ROOT from config over exactly the sources the STRATEGY declares, so the
    # dir -> output-key map stays single-sourced with ``_PRECOMPUTED_SOURCE_OUTPUT_KEYS``. The names
    # come from the module-level tuple rather than from a constructed strategy: constructing one just
    # to read a constant would make the source list depend on the constructor's own defaults.
    data_sources = {name: _PRECOMPUTED_SOURCE_OUTPUT_KEYS[name] for name in QWEN_EDIT_DATA_SOURCES}
    dataset = PrecomputedDataset(
        config.data.preprocessed_data_root,
        data_sources=data_sources,
        strict=config.data.strict_precomputed_pairing,
    )
    # The payload version is printed on EVERY run, not only a dropping one: it is the only place a
    # log says which generation of text cache this run trained from, and the version is what carries
    # the empty-caption pair. A rate-0 run on a v1 root is legal and trains unchanged.
    from signet_trainer.prep.qwen_edit_encode import (  # noqa: PLC0415
        QWEN_EDIT_TEXT_PAYLOAD_VERSION,
        assert_qwen_edit_dropout_ready,
    )

    print(
        f"[qwen_edit_train] dataset: {len(dataset)} sample(s) from "
        f"{config.data.preprocessed_data_root} over {sorted(data_sources)} "
        f"(this build writes text payload version {QWEN_EDIT_TEXT_PAYLOAD_VERSION})."
    )

    # ⛔ THE DROPOUT READER GUARD, and it runs BEFORE the arch gate on purpose. Nothing else on this
    # path opens a text payload — ``_text_payload`` reads by KEY, not by version — so a v1 cache
    # under a non-zero rate would load, pass the gate, pay the ~40.9 GiB transformer load, and raise
    # from inside the strategy at whichever step the first draw fires. Gated on rate > 0 so a rate-0
    # run on a v1 root stays byte-identical and is never forced to re-encode.
    if config.qwen_edit.caption_dropout_rate > 0.0:
        checked = assert_qwen_edit_dropout_ready(config.data.preprocessed_data_root)
        print(
            f"[qwen_edit_train] caption dropout is ON — {checked} text payload(s) carry the "
            f"empty-caption pair."
        )

    # ── (3) the SHARED arch gate — abort BEFORE any training spend ────────────────────────────────
    # release defaults to False and no model= is passed, so the gate LOADS the transformer and hands
    # it back: one load for the whole run. ``text_embed_dim`` is threaded so the config's declared
    # 3584 is CHECKED against the live ``txt_in`` rather than believed.
    gate_line, transformer = run_qwen_edit_arch_gate(
        str(roots.weights / config.model.model_id),
        device=gate_device,
        dtype=torch_dtype,
        config_source=(
            str(roots.weights / config.model.pipeline_root_id)
            if config.model.pipeline_root_id
            else None
        ),
        text_embed_dim=config.qwen_edit.text_embed_dim,
    )
    print(f"[qwen_edit_train] {gate_line}")
    if transformer is None:  # defensive: release=False must always return the proved model
        raise RuntimeError(
            "[qwen_edit_train] the arch gate returned no model. This stage must train the very "
            "transformer the gate just proved — re-loading would be an expensive mistake and would "
            "train a model the gate never inspected."
        )

    # ── (4) qfloat8 — on the UN-WRAPPED transformer, BEFORE inject_lora ───────────────────────────
    quantize_qwen_edit(
        transformer, what="the Qwen-Image-Edit transformer", stage_device=quantize_stage_device
    )

    # ── (5) inject the 14-leaf PATH-REGEX adapter (GC before get_peft_model — TRAIN-06) ───────────

    # THE STAGED-QUANTIZE RESIDENCY FIX, and it is a NO-OP on the Modal path.
    # ``quantize_qwen_edit`` with ``stage_device`` set walks the blocks one at a time —
    # ``block.to(stage_device)`` -> quantize + freeze -> ``block.to("cpu")``
    # (models/qwen_edit_loader.py:932-938) — and its SECOND pass (:944-945) quantizes and
    # freezes the whole module on whatever device each leaf is already on, i.e. CPU. A staged
    # run therefore ends with the model entirely on the host, and every step after it would
    # silently train there. Modal never stages (``quantize_stage_device`` is None and the model
    # is already resident), so this branch is not taken and the Modal call sequence is unchanged.
    if quantize_stage_device is not None:
        transformer.to("cuda")
    # ``resolved_lora_targets()`` rather than ``or <fallback>``: on this family the value is a bare
    # ``str`` regex, and the ``x or FALLBACK`` idiom keeps a regex intact but would silently
    # substitute the list-shaped LTX default for an empty one — matching zero modules here.
    gc.collect()
    lora_config = build_lora_config(
        rank=config.lora.rank,
        alpha=config.lora.alpha,
        dropout=config.lora.dropout,
        targets=config.resolved_lora_targets(),
    )
    model = inject_lora(
        transformer, lora_config, gradient_checkpointing=config.training.gradient_checkpointing
    )
    del transformer
    gc.collect()
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(
        f"[qwen_edit_train] injected the qwen_edit adapter over "
        f"{'a path regex' if isinstance(config.resolved_lora_targets(), str) else 'a suffix list'} "
        f"— {len(trainable)} trainable tensor(s), {sum(p.numel() for p in trainable)} params, "
        f"rank={config.lora.rank} alpha={config.lora.alpha} (PEFT scale "
        f"{config.lora.alpha / config.lora.rank:.1f}; the chain's HARD LOCK is rank == alpha)."
    )

    # ── (6) the family seam: ONE table resolves both of train_loop's model-specific arguments ─────
    # ``pack_fn`` is supplied because the cache stores [C, F, H, W] latents; the strategy REFUSES a
    # latent-form payload with pack_fn=None rather than transcribing the 2x2 pack twice.
    # ``blank_latent_fn`` and ``sigma_fn`` are deliberately NOT supplied and must stay unset:
    #   * every slot — including a declared blank — was ENCODED at pre-encode time, so a training
    #     batch never has a gap to synthesize; a blank_latent_fn here could only mask a cache that
    #     is actually incomplete, which assert_qwen_edit_cache_complete already refuses;
    #   * the sigma is INJECTED into the batch by build_qwen_edit_step_fn from the same index its
    #     bell-curve weight came from. A sigma_fn would draw independently of that bookkeeping and
    #     silently decouple the loss weight from the timestep it weights.
    #   * ``seed`` is threaded because the caption-dropout draw is STATELESS over
    #     ``(idx, step, seed)`` rather than drawn from the step's torch.Generator — see
    #     ``conditioning/qwen_edit.caption_dropout_for``. The strategy refuses ``seed=None`` once the
    #     rate is non-zero; at rate 0 it is inert.
    strategy = QwenEditStrategy(
        control_slots=config.qwen_edit.control_slots,
        blank_slot_fill=config.qwen_edit.blank_slot_fill,
        caption_dropout_rate=config.qwen_edit.caption_dropout_rate,
        seed=config.training.seed,
        pack_fn=qwen_edit_image_rows,
        max_packed_rows=config.qwen_edit.max_packed_rows,
        device=device,
        dtype=torch_dtype,
    )
    # timestep_weighting comes from the CONFIG, not the builder default: leaving it at the default
    # made the documented unweighted-loss ablation reachable only by editing source, i.e. an
    # untracked change driving a metered A100 with nothing on disk recording that the run departed
    # from the bell curve. Default True == the locked recipe, so this changes no existing run.
    hooks = build_loop_hooks(
        "qwen_edit",
        strategy=strategy,
        seed=config.training.seed,
        timestep_weighting=config.qwen_edit.timestep_weighting,
    )
    print(
        f"[qwen_edit_train] timestep_weighting={config.qwen_edit.timestep_weighting} "
        f"({'the locked bsmntw bell curve — every proven house chain' if config.qwen_edit.timestep_weighting else 'UNWEIGHTED ABLATION — this run departs from the recipe'})."
    )
    # Stated next to timestep_weighting because it is the same KIND of fact: a recipe knob whose
    # written value and realized behaviour parted company upstream. The realized fraction is printed
    # per drop by the step closure; this is the target it will be read against.
    print(
        f"[qwen_edit_train] caption_dropout_rate={config.qwen_edit.caption_dropout_rate:g} "
        f"({'the caption is swapped for the EMPTY caption on that fraction of steps, drawn per (sample, step) from training.seed' if config.qwen_edit.caption_dropout_rate > 0 else 'OFF — every step trains against its own caption; this reproduces all three proven house chains, which trained at an effective 0'})."
    )

    ckpt_manager = CheckpointManager(
        roots.checkpoints / config.output_dir, keep_n=config.training.keep_checkpoints
    )
    if should_warm_start(ckpt_manager.find_latest() is not None, config.training.init_adapter_path):
        from signet_trainer.lora.peft import load_adapter_into  # noqa: PLC0415

        init_dir = roots.checkpoints / config.training.init_adapter_path
        load_adapter_into(model, init_dir)
        print(
            f"[qwen_edit_train][chain] warm-started from {init_dir} (fresh optimizer, step 0) — "
            "the config layer already proved the target set is BYTE-EQUAL to the family default, "
            "which is what makes a rank-shaped warm start loadable."
        )

    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config, total_steps=config.training.max_steps)
    final_step = train_loop(
        model,
        dataset,
        optimizer,
        scheduler,
        # ⚠ Handed to the loop for signature compatibility and DELIBERATELY UNUSED by the qwen step:
        # ``FlowMatchingSchedule`` draws a shifted logit-normal, while every proven qwen chain trained
        # under a discrete uniform draw over a linear 1000..1 grid, weighted by the bsmntw bell curve.
        # ``train/qwen_edit_step.py`` records the divergence; the loop's ``rng`` still drives the
        # draw, so the schedule stays reproducible from ``training.seed``.
        FlowMatchingSchedule(uniform_prob=config.training.uniform_prob),
        ckpt_manager,
        config,
        checkpoints_vol,  # commit-per-save: a preemption cannot vanish an uncommitted checkpoint.
        step_fn=hooks.step_fn,
        collate_fn=hooks.collate_fn,
    )
    print(f"[qwen_edit_train] loop done — reached step {final_step}/{config.training.max_steps}.")

    # ── (7) commit-or-vanish (Pitfall 3) ─────────────────────────────────────────────────────────
    commit()
    print(
        f"[qwen_edit_train] done — checkpoints committed to signe-trainer-checkpoints under "
        f"{config.output_dir}/ (commit-or-vanish: 'done' is the file on the Volume, not a log line)."
    )


def run_qwen_edit_sample(
    config: Any,
    *,
    roots: QwenEditRoots,
    commit: Callable[[], None] = _noop,
    reload: Callable[[], None] = _noop,
) -> None:
    """Stage 4 (qwen_edit) — the A/B-prompt x checkpoint-BAND render grid.

    ⛔ This does NOT extend ``inference/sampler.py``. That file is ltx-trainer's ``ValidationSampler``
    plus STG plus the two-stage upscaler — all LTX-only concepts with no Qwen meaning, and importing
    it here would quietly invite someone to pass this family an ``stg_scale``.

    **Checkpoint selection on this family is a BAND, not a winner.** The shipped deliverable of a
    chained-edit round is three checkpoints, and the render's unit of work is the whole band: the
    members share ``output_dir``, ``seed``, the held-out control set and their prompt pair, so they
    write identical FILENAMES and differ only in the render-dir identity. ``CheckpointBand`` +
    ``plan_qwen_edit_columns`` own that layout; ``expected_qwen_edit_band_keys`` is what a watcher
    asks "did the whole band land?" with.

    **ONE model renders every column.** The base row is the SAME PEFT-wrapped transformer under
    ``disable_adapter()`` (``qwen_edit_render_context``), and each band member is that same wrapper
    with the next checkpoint loaded into it — never a second transformer and never a second load.
    That is H3's reason (``fns.py:4356-4359``) applied to a family where it is if anything stronger:
    §8 reads convergence as base-vs-LoRA DIVERGENCE, so "identical seed, identical everything except
    the adapter" has to be a fact rather than a claim.

    Body order, and every step is load-bearing:

      0. ``_qwen_edit_require_backend`` — the signet-side modules, named before anything loads;
      1. the cold-path probe (diffusers / transformers / peft / PIL / optimum.quanto);
      2. config re-parse + family assert, in-container, before any spend;
      3. THE RENDER REQUEST — the band and the held-out inputs, both DECLARED. Nothing here is
         inferred: ``entrypoint._qwen_edit_config_gaps`` refuses the same two absences at $0 before
         dispatch, and this is the in-container mirror of that refusal (a passing local gate proves
         nothing about what actually reached the container);
      4. the band members are resolved against the CHECKPOINTS Volume and each one must be a
         COMPLETE checkpoint dir — the same completeness filter ``find_latest`` applies, so a
         half-written directory can never be pinned into a render either;
      5. the arch gate, UNCONDITIONAL and FIRST among the loads. No flag skips it and none stops
         after it; it hands back the very transformer this render uses, so the run pays for one load;
      6. ``quantize_qwen_edit`` on the UN-WRAPPED transformer (the recipe's order — ``assert_qwen_
         edit_not_peft_wrapped`` enforces it) then ``inject_lora`` over the 14-leaf path regex;
      7. the other four pipeline components from the mounted Volume, and ``build_qwen_edit_pipeline``,
         which pins the static scheduler AFTER construction and verifies the pin before returning;
      8. render — base columns first, then each band member in band order, resuming any cell already
         on the Volume and committing per image;
      9. the gallery + the §8 divergence read, then commit-or-vanish.

    ⚠ ``validation.prompts`` is NOT this grid's prompt source and is deliberately not read here. §8's
    A/B pair belongs to its held-out INPUT (same input, two prompts, side by side), so the prompts
    travel with the control images in ``qwen_edit.render_inputs``; a flat list cannot say which entry
    is A, which is B, or which input either belongs to. Refusing on ``validation.prompts`` would be
    refusing on a field the render never reads. ``validation.seed`` / ``width`` / ``height`` ARE read.

    ⚠ ``validation.guidance_scale`` and ``validation.num_inference_steps`` are also NOT read: the §8
    inference settings are locked in ``models/qwen_edit_pipeline.QWEN_EDIT_RENDER_RECIPE`` (30 steps,
    true_cfg 4.0, CFGNorm, the static scheduler reparameterisation, LoRA strength 1.0, a non-empty
    negative prompt) in the same sense that ``quantize_qwen_edit``'s qfloat8 is locked. The
    entrypoint refuses a config that CONTRADICTS the recipe, so nothing is silently overridden — and
    ``guidance_scale`` would in any case map to ``true_cfg_scale`` and never to the pipeline's
    ``guidance_scale=``, which this checkpoint ignores for want of a guidance embedder.
    ⚙ OFF-MODAL SEAM. ``config`` arrives ALREADY LOADED (the wrapper owns the in-container
    re-validation); ``roots`` replaces the mount constants; ``commit`` / ``reload`` are
    ``checkpoints_vol``'s methods on Modal and no-ops off it.
    """
    _qwen_edit_require_backend(
        "signet_trainer.inference.qwen_edit_layout",
        "signet_trainer.models.qwen_edit_loader",
        "signet_trainer.models.qwen_edit_pipeline",
    )

    # ── (1) COLD-PATH IMPORT PROBE ────────────────────────────────────────────────────────────────
    _qwen_edit_cold_path_probe("qwen_edit_sample")

    import hashlib  # noqa: PLC0415
    import shutil  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    from signet_trainer.inference.grid import write_qwen_edit_gallery  # noqa: PLC0415
    from signet_trainer.inference.qwen_edit_layout import (  # noqa: PLC0415
        CheckpointBand,
        QwenEditHeldOutInput,
        plan_qwen_edit_columns,
        plan_qwen_edit_rows,
        qwen_edit_cell_relpath,
        qwen_edit_control_ids,
        render_qwen_edit_sample,
    )
    from signet_trainer.inference.samples_layout import samples_root  # noqa: PLC0415
    from signet_trainer.lora.peft import (  # noqa: PLC0415
        build_lora_config,
        inject_lora,
        load_adapter_into,
    )
    from signet_trainer.models.qwen_edit_loader import (  # noqa: PLC0415
        assert_qwen_edit_text_encoder_vision,
        load_qwen_edit_text_encoder,
        load_qwen_edit_vae,
        quantize_qwen_edit,
    )
    from signet_trainer.models.qwen_edit_pipeline import (  # noqa: PLC0415
        QWEN_EDIT_RENDER_RECIPE,
        build_qwen_edit_pipeline,
    )
    from signet_trainer.train.checkpoint import CheckpointManager  # noqa: PLC0415

    if not config.model.pipeline_root_id:
        raise RuntimeError(
            "[qwen_edit_sample] config.model.pipeline_root_id is unset. The render needs the "
            "pipeline ROOT because the Qwen2.5-VL PROCESSOR lives at <root>/processor — NOT beside "
            "the text encoder, and NOT at the root itself; both were tried on live hardware and "
            "both failed. Add to the config's `model:` block:\n"
            "    pipeline_root_id: qwen-image-edit-2511"
        )
    seed = int(config.validation.seed)
    width, height = int(config.validation.width), int(config.validation.height)
    device, dtype = "cuda", torch.bfloat16
    recipe = QWEN_EDIT_RENDER_RECIPE

    # ── (3) THE RENDER REQUEST — declared, never inferred ─────────────────────────────────────────
    # The in-container mirror of ``entrypoint._qwen_edit_config_gaps``' sample arm. Both exist for
    # the reason ``modal/app.py``'s download_image banner states in one sentence: a passing local
    # gate proves nothing about what reached the container. ``getattr`` with a default rather than
    # attribute access, exactly as the entrypoint does, because these are DECLARED GAPS in the
    # schema today — a plain read would raise AttributeError instead of naming the missing field.
    declared_band = tuple(getattr(config.qwen_edit, "render_checkpoint_band", ()) or ())
    declared_inputs = tuple(getattr(config.qwen_edit, "render_inputs", ()) or ())
    if not declared_band:
        raise RuntimeError(
            "[qwen_edit_sample] qwen_edit.render_checkpoint_band is unset or empty — there is no "
            "adapter to render. §8 makes the BAND the deliverable unit ('checkpoint selection = a "
            "band, not a winner'), and find_latest() is deliberately NOT the fallback: it is a "
            "moving target while a training run commits, and since the render directory is keyed on "
            "the checkpoint NAME every re-dispatch would land in a fresh directory and resume "
            "nothing (H3's D-10-DEF-19). Declare the ordered band-member directory names."
        )
    if not declared_inputs:
        raise RuntimeError(
            "[qwen_edit_sample] qwen_edit.render_inputs is unset or empty — there is nothing "
            "held-out to render. §8 renders every held-out input under BOTH prompt modes (A "
            "style-only, B content-named) side by side; the pair IS the trace-vs-reinterpret "
            "measurement. Declare one entry per input: {id, images (one per control slot, in slot "
            "order), prompts (keyed by the QWEN_EDIT_PROMPT_MODES ids)}."
        )

    band = CheckpointBand.of(declared_band)
    columns = plan_qwen_edit_columns(band)
    # The manifest-free control resolution: each entry names its own images, in SLOT ORDER, so no
    # directory-scan convention is invented here (the pre-encode's positional rule, one layer up).
    # A path is Volume-relative by convention but an absolute one is accepted, the same way
    # ``h3_sample`` treats ``data.metadata_path`` — silently resolving an absolute path under the
    # mount would 404 for a reason nobody could read.
    control_slots = int(config.qwen_edit.control_slots)
    held_out: list[QwenEditHeldOutInput] = []
    control_images: dict[str, list[Any]] = {}
    staged_thumbs: dict[str, list[tuple[Path, str]]] = {}
    for index, entry in enumerate(declared_inputs):
        input_id = str(getattr(entry, "id", "") or "")
        images = tuple(getattr(entry, "images", ()) or ())
        prompts = dict(getattr(entry, "prompts", {}) or {})
        if not input_id or not images or not prompts:
            raise RuntimeError(
                f"[qwen_edit_sample] qwen_edit.render_inputs[{index}] is incomplete (id="
                f"{input_id!r}, {len(images)} image(s), {len(prompts)} prompt(s)). Every held-out "
                "input needs an id — it is the render key's conditioning slot AND the stem of every "
                "file it renders — its ordered per-slot images, and a prompt for both §8 modes."
            )
        if len(images) != control_slots:
            raise RuntimeError(
                f"[qwen_edit_sample] qwen_edit.render_inputs[{index}] ({input_id!r}) declares "
                f"{len(images)} control image(s) but qwen_edit.control_slots is {control_slots}. "
                "The mapping is POSITIONAL — image i fills slot i, which is what the prompt's "
                "ctrl_img_{i+1} addresses — so a short list does not render a smaller grid, it "
                "renders the WRONG request under the right label."
            )
        opened: list[Any] = []
        thumbs: list[tuple[Path, str]] = []
        for slot, raw in enumerate(images):
            declared_path = Path(str(raw))
            source = declared_path if declared_path.is_absolute() else roots.dataset / declared_path
            if not source.exists():
                raise RuntimeError(
                    f"[qwen_edit_sample] control image for {input_id!r} slot {slot} does not exist: "
                    f"{source}. Declared as {raw!r}; a relative path resolves under the dataset "
                    "Volume mount. Refusing before the arch gate rather than after ~40 GiB of "
                    "loads — the missing file is the cheapest thing in this stage to discover."
                )
            # RGB, explicitly: the VAE encodes three channels, and an RGBA or paletted control would
            # either raise deep inside the pipeline's own preprocessing or silently drop its alpha.
            # This is the one image transform performed here — the SIZE stays the source's, because
            # the pipeline resizes it itself at both budgets and
            # ``assert_qwen_edit_control_geometry`` proves those two resizes equal signet's geometry.
            # Pre-resizing here would resample every image twice.
            opened.append(Image.open(source).convert("RGB"))
            thumbs.append((source, f"controls/{input_id}_slot{slot}{source.suffix or '.png'}"))
        held_out.append(
            QwenEditHeldOutInput(
                input_id=input_id,
                prompts=prompts,  # refuses a missing/blank/unknown mode id in __post_init__
                control_imgs=tuple(rel for _src, rel in thumbs),
                label=str(getattr(entry, "label", "") or "") or None,
            )
        )
        control_images[input_id] = opened
        staged_thumbs[input_id] = thumbs

    control_ids = qwen_edit_control_ids(held_out)  # refuses a duplicate id; order PRESERVED
    render_root = roots.checkpoints / samples_root(config.output_dir, config.model.family)
    print(
        f"[qwen_edit_sample] {len(held_out)} held-out input(s) x {len(columns)} column(s) "
        f"= {len(held_out) * len(columns)} image(s) at seed {seed}, {width}x{height}; "
        f"{band.describe()}; recipe {recipe.describe()}. Renders land under {render_root} "
        "(A/B prompt modes are SUBDIRS of one render dir, not two dirs — the mode is not an "
        "identity axis, so a row whose A half landed can never read as a complete render)."
    )

    # ── (4) the band, resolved against the checkpoints Volume ─────────────────────────────────────
    reload()
    ckpt_root = roots.checkpoints / config.output_dir
    member_dirs: dict[str, Any] = {}
    for member in band.members:
        candidate = ckpt_root / member
        if not CheckpointManager.is_complete(candidate):
            available = sorted(p.name for p in ckpt_root.glob("checkpoint-step-*") if p.is_dir())
            raise RuntimeError(
                f"[qwen_edit_sample] band member {member!r} is not a COMPLETE checkpoint dir at "
                f"{candidate} (it needs both the adapter and training_state.pt — the same "
                f"completeness filter find_latest applies, so a half-written dir can never be "
                f"rendered either). Available: {available}. The whole band is checked BEFORE the "
                "arch gate: discovering member 3 is missing after two members have rendered wastes "
                "the expensive half of this stage."
            )
        member_dirs[member] = candidate
    print(
        f"[qwen_edit_sample] band verified on the Volume: "
        f"{', '.join(str(member_dirs[m].name) for m in band.members)}."
    )

    # ── (5) THE ARCH GATE — unconditional, first, and it hands back the model this render uses ────
    gate_line, transformer = run_qwen_edit_arch_gate(
        str(roots.weights / config.model.model_id),
        device=device,
        dtype=dtype,
        config_source=str(roots.weights / config.model.pipeline_root_id),
        text_embed_dim=config.qwen_edit.text_embed_dim,
    )
    print(f"[qwen_edit_sample] {gate_line}")
    if transformer is None:  # defensive: release=False must always return the proved model
        raise RuntimeError(
            "[qwen_edit_sample] the arch gate returned no model. This stage must render with the "
            "very transformer the gate just proved — re-loading would pay for 40.9 GiB twice and "
            "would render with a model the gate never inspected."
        )

    # ── (6) qfloat8 on the UN-WRAPPED transformer, then the 14-leaf adapter ───────────────────────
    # Order is the recipe's and it is enforced rather than remembered: ``quantize_qwen_edit`` calls
    # ``assert_qwen_edit_not_peft_wrapped``. ``resolved_lora_targets()`` (never ``x or FALLBACK``):
    # on this family the value is a bare regex ``str``, and the idiom would substitute the
    # list-shaped LTX default for an empty one — matching zero modules here.
    quantize_qwen_edit(transformer, what="the Qwen-Image-Edit transformer")
    adapted = inject_lora(
        transformer,
        build_lora_config(
            rank=config.lora.rank,
            alpha=config.lora.alpha,
            dropout=0.0,  # a render is not a training step; dropout would randomise the comparison
            targets=config.resolved_lora_targets(),
        ),
        gradient_checkpointing=config.training.gradient_checkpointing,
    )
    del transformer
    adapted.eval()  # inject_lora leaves the model in train mode + grad checkpointing (TRAIN-06)
    print(
        f"[qwen_edit_sample] adapter injected over "
        f"{'a path regex' if isinstance(config.resolved_lora_targets(), str) else 'a suffix list'} "
        f"— rank={config.lora.rank} alpha={config.lora.alpha} (PEFT scale "
        f"{config.lora.alpha / config.lora.rank:.1f}, which IS §8's LoRA strength "
        f"{recipe.lora_scale}). ONE wrapper renders every column: the base row is this model under "
        "disable_adapter(), each band member is this model with the next checkpoint loaded in."
    )

    # ── (7) the other four components, and the pipeline ───────────────────────────────────────────
    text_encoder = load_qwen_edit_text_encoder(
        str(roots.weights / config.model.text_encoder_id), device=device, dtype=dtype
    )
    # The VISION half is not optional: the pipeline passes pixel_values + image_grid_thw, and a
    # text-only LLM in this slot fails with "mat1 and mat2 shapes cannot be multiplied
    # (5376x1280 and 3840x1280)" — a real failure this house already hit and fixed.
    # ``qwen_vl_vision_census`` returns {"total", "vision", "examples"} and never a "summary" — the
    # line here subscripted one, so this stage died with KeyError AFTER the arch gate, qfloat8, the
    # adapter injection and a ~40.9 GiB load, i.e. at the most expensive possible moment and only
    # ever on real weights. Measured on the live encoder: 1446 tensors / 714 vision; a text-only
    # impostor reads 339 / ZERO, loads clean, and dies deep in the forward instead.
    vision_census = assert_qwen_edit_text_encoder_vision(
        text_encoder, what="the Qwen2.5-VL text encoder"
    )
    print(
        f"[qwen_edit_sample] the Qwen2.5-VL text encoder carries its VISION tower — "
        f"{vision_census['vision']} vision tensor(s) of {vision_census['total']} total "
        f"(e.g. {', '.join(vision_census['examples'])}). Counts rather than a bare OK: a text-only "
        f"encoder in this slot loads without complaint and fails as an unattributed matmul shape "
        f"error once the pipeline feeds it pixel_values."
    )
    quantize_qwen_edit(text_encoder, what="the Qwen2.5-VL text encoder")
    vae = load_qwen_edit_vae(str(roots.weights / config.model.vae_id), device=device, dtype=dtype)
    processor = _qwen_edit_load_processor(
        str(roots.weights / config.model.pipeline_root_id / "processor")
    )
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise RuntimeError(
            "[qwen_edit_sample] the loaded processor exposes no .tokenizer, and "
            "QwenImageEditPlusPipeline takes the tokenizer and the processor as SEPARATE "
            f"components ({type(processor).__name__!r} was loaded from "
            f"{roots.weights / config.model.pipeline_root_id / 'processor'}). AutoProcessor resolves "
            "the concrete class from the checkpoint's own processor_class, so an unexpected class "
            "here means the mounted snapshot is not a Qwen2.5-VL processor."
        )
    # ── the checkpoint's OWN scheduler config, read off the Volume beside the weights ─────────────
    # Not optional and not a nicety. §8 pins exactly two fields (shift, use_dynamic_shifting); every
    # OTHER field of the schedule — shift_terminal, time_shift_type, base_shift/max_shift,
    # stochastic_sampling — belongs to the checkpoint, and building from
    # FlowMatchEulerDiscreteScheduler() library defaults silently substitutes diffusers' values for
    # all of them. Both existing pin checks stay green through that substitution because they read
    # only the two pinned fields, and the render still produces a plausible image — so the §8
    # divergence read blames the adapter. build_qwen_edit_pipeline now REFUSES a None config, and
    # assert_qwen_edit_scheduler_pinned verifies field-by-field that this config actually survived.
    from diffusers import FlowMatchEulerDiscreteScheduler  # noqa: PLC0415 — function-local

    shipped_scheduler_config = FlowMatchEulerDiscreteScheduler.from_pretrained(
        str(roots.weights / config.model.pipeline_root_id),
        subfolder="scheduler",
        local_files_only=True,
    ).config
    print(
        f"[qwen_edit_sample] inheriting the checkpoint's shipped scheduler config from "
        f"{config.model.pipeline_root_id}/scheduler — "
        f"shift_terminal={shipped_scheduler_config.get('shift_terminal', None)!r} "
        f"time_shift_type={shipped_scheduler_config.get('time_shift_type', None)!r} "
        f"base_shift={shipped_scheduler_config.get('base_shift', None)!r} "
        f"max_shift={shipped_scheduler_config.get('max_shift', None)!r}. Only shift and "
        f"use_dynamic_shifting are overridden by §8; the rest is the checkpoint's own schedule."
    )

    pipeline = build_qwen_edit_pipeline(
        transformer=adapted,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        processor=processor,
        scheduler_config=shipped_scheduler_config,
    )
    print(
        f"[qwen_edit_sample] pipeline assembled ({type(pipeline).__name__}); scheduler pinned to "
        "the §8 STATIC reparameterisation AFTER construction and verified field-by-field against "
        "the shipped config — the trap on this family is that a pipeline factory rebuilds its own "
        "default-shift scheduler, and the symptom is a muddy render that reads as a bad adapter."
    )

    # ── (8) render — base first, then each band member, resuming and committing per image ─────────
    # Stage the control thumbnails INTO the render root so the gallery is self-contained: the
    # sources live on the dataset Volume, and a page committed to the checkpoints Volume that linked
    # back to them would show broken control tiles wherever it is actually read.
    for input_id, thumbs in staged_thumbs.items():
        for source, rel in thumbs:
            destination = render_root / rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists() or destination.stat().st_size == 0:
                shutil.copyfile(source, destination)

    rendered, resumed = 0, 0

    def _cell(column: Any, item: QwenEditHeldOutInput, *, adapter: bool) -> Path:
        """Render ONE cell, or resume it. The path comes from the SINGLE column->file join.

        ``qwen_edit_cell_relpath`` is the one transcription of ``<render dir>/<render_subdir>/
        <input>_s<seed>.png``, and the gallery reads the same function's answer back through
        ``row[column.row_key]``. Composing a second spelling here is how a grid comes to reference
        files that exist under different names — every tile falls back to 'generation failed' on a
        render that succeeded, or one column's file is found under another column's key.
        """
        nonlocal rendered, resumed
        out_path = render_root / qwen_edit_cell_relpath(
            column, input_id=item.input_id, seed=seed, control_ids=control_ids
        )
        if out_path.exists() and out_path.stat().st_size > 0:
            # Non-empty, not merely present: a container killed mid-save leaves a 0-byte file, and
            # skipping THAT would put a corrupt cell in the grid rather than re-render it.
            resumed += 1
            print(f"[qwen_edit_sample] resume — {column.row_key} / {item.input_id} already rendered.")
            return out_path
        render_qwen_edit_sample(
            pipeline=pipeline,
            control_images=control_images[item.input_id],
            prompt=item.prompts[column.mode.id],
            out_path=out_path,
            seed=seed,
            width=width,
            height=height,
            adapter=adapter,
        )
        # COMMIT-OR-VANISH, per image (h3_sample's per-clip commit): a render that is not on the
        # Volume did not happen, and a preemption at cell 11 of 12 must not lose the other eleven.
        commit()
        rendered += 1
        return out_path

    # The BASE columns, once for the whole band — ``qwen_edit_render_dir`` keys them on the reserved
    # ``base`` token precisely so they are not re-rendered per member into byte-identical files.
    base_paths: dict[tuple[str, str], Path] = {}
    for column in (col for col in columns if col.is_base):
        for item in held_out:
            base_paths[(item.input_id, column.mode.id)] = _cell(column, item, adapter=False)
    print(f"[qwen_edit_sample] BASE columns done — the §8 divergence reference, at seed {seed}.")

    member_paths: dict[tuple[str, str, str], Path] = {}
    for member in band.members:
        load_adapter_into(adapted, member_dirs[member])
        lora_b, live = _qwen_edit_adapter_is_live(adapted)
        if live == 0:
            raise RuntimeError(
                f"[qwen_edit_sample] band member {member!r} loaded {lora_b} lora_B tensor(s) and "
                "EVERY ONE is zero, so this adapter is the identity by construction: its columns "
                "would be the base column's pixels under a checkpoint's label, and §8's divergence "
                "read would report 'not converging' for a checkpoint that never participated. PEFT "
                "initialises lora_B to zero, so this is what an adapter that failed to load looks "
                f"like — check {member_dirs[member]}. Refusing before the member's renders."
            )
        print(
            f"[qwen_edit_sample] loaded {member} — {live}/{lora_b} lora_B tensor(s) non-zero. This "
            "reads WEIGHTS, not outputs: it proves the adapter is not the identity, not that it "
            "moves this render perceptibly (that is the grid's job, and §8 says read samples)."
        )
        for column in (col for col in columns if col.checkpoint == member):
            for item in held_out:
                member_paths[(member, item.input_id, column.mode.id)] = _cell(
                    column, item, adapter=True
                )

    # ── (9) the gallery, the §8 divergence read, and commit-or-vanish ─────────────────────────────
    # The rows come from the planner, so the render loop assembles no dict of its own and the page
    # can only reference paths the join above produced.
    index_path = write_qwen_edit_gallery(
        plan_qwen_edit_rows(held_out, columns, seed=seed),
        render_root / "index.html",
        {
            # EXACTLY the banner's allowlist, every value from the LOCKED recipe rather than from a
            # config field the render does not read — a banner that describes a render nobody
            # performed is the failure h3_sample records for its own width/height (fns.py:4808).
            "steps": recipe.steps,
            "true_cfg": recipe.true_cfg,
            "cfg_norm": recipe.cfg_norm,
            "width": width,
            "height": height,
            "lora_scale": recipe.lora_scale,
            "checkpoint_band": band.describe(),
        },
        columns=columns,
    )

    # §8: *"convergence is read as base-vs-LoRA divergence … if the sample is essentially the base
    # render, it isn't converging."* Byte-identity is the strongest possible form of "essentially
    # the base render" and the only one measurable without a perceptual metric, so it is REPORTED
    # rather than judged: a non-zero count is a finding for the operator reading the grid, and the
    # hard refusal for the degenerate cause (an adapter that never loaded) already fired above.
    def _digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""

    identical = [
        f"{member}/{input_id}/{mode_id}"
        for (member, input_id, mode_id), path in member_paths.items()
        if _digest(path) and _digest(path) == _digest(base_paths.get((input_id, mode_id), path))
    ]
    commit()
    print(
        f"[qwen_edit_sample] done — {rendered} image(s) rendered, {resumed} resumed from the "
        f"Volume, gallery at {index_path} (committed to signe-trainer-checkpoints). §8 divergence "
        f"read: {len(identical)} of {len(member_paths)} adapter cell(s) are BYTE-IDENTICAL to their "
        f"base cell{': ' + ', '.join(identical) if identical else ''}. Zero is the expected result; "
        "anything else means those cells are the base render under a checkpoint's label."
    )
