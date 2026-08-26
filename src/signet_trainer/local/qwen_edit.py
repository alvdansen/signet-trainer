"""The local (off-Modal) ``qwen_edit`` runner -- BETA / UNTESTED (see the package docstring).

It does NOT reimplement the stages. ``--mode preprocess`` and ``--mode train`` call
``stages/qwen_edit.py``'s ``run_qwen_edit_preprocess`` / ``run_qwen_edit_train`` -- the same bodies
``modal/fns.py``'s gated functions call -- with the three Volume mounts replaced by plain
directories and the commit callbacks replaced by no-ops. The order of operations, the two-phase
residency discipline, the arch gate, the loud-failure completeness guard and the dropout reader
guard are therefore INHERITED rather than restated, and a divergence between the local and the
metered path would have to be a divergence inside one shared function.

What this module owns is the GATE, mirroring ``local/runner.py``'s ltx sequence exactly::

    refusals (every applicable reason at once) -> resolve local paths (existence-checked BEFORE
      any load) -> dry-run shape gate -> ``--dry-run-only`` return, BEFORE ``import torch``
      -> torch -> CUDA probe -> cold-path dependency probe -> free-VRAM floor -> plan print
      -> explicit approve -> ``preflight_done = True`` -> the stage body

⚠ THE PLAN PRINT CARRIES WORK, NOT MONEY. No ``[signet-cost]`` line, no ledger read or write, no
dollar figure: there is no meter on your own card, and printing an ``est_usd`` derived from
``modal.hourly_rate_usd`` would be a fabricated number -- exactly what ``modal/entrypoint.py``
refuses to do for the render-batch note ("*inventing one to feed a money gate is the opposite of
what the gate is for*"). The approval pause stays anyway: the meter here is wall-clock, electricity
and an untested path.

⚠ AND NO COMMIT-OR-VANISH LANGUAGE. On Modal "done" is the file on the Volume, because an
uncommitted checkpoint dies with the container. Locally "done" is the checkpoint directory on your
disk the moment ``CheckpointManager.save`` returns -- earlier, and weaker, since there is no atomic
publish. Saying "committed" here would describe a durability event that does not happen.

Module top stays STDLIB + config-loader light so the refusal / path / plan logic is unit-testable on
CPU with no torch, diffusers, peft or optimum.quanto installed. Heavy imports live inside
:func:`run`, past the point of no return.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from signet_trainer.local import DEFAULT_MIN_FREE_VRAM_GIB, ROADMAP_ISSUE
from signet_trainer.local.runner import EXIT_NOT_APPROVED, EXIT_REFUSED, common_refusals
from signet_trainer.stages.qwen_edit_gaps import (
    QWEN_EDIT_STAGE_MODULES,
    _qwen_edit_config_gaps,
    qwen_edit_encode_params,
    qwen_edit_missing_stage_modules,
)

FAMILY = "qwen_edit"

#: The two stages that need one card and no Volume. ``sample`` is refused -- see :func:`refusals`.
SUPPORTED_MODES = ("preprocess", "train")

#: Subtracted from the card's TOTAL to report ``usable`` in the plan's vram line. A PRINTED constant
#: rather than a hidden one: the difference between "total" and "what a run may plan to use" is the
#: CUDA context, allocator fragmentation and whatever the display server holds, and an operator
#: reading a row-ceiling recommendation has to see the margin it was computed with. It predicts
#: nothing and clamps nothing.
GPU_HEADROOM_GIB = 2.0


def refusals(config: Any, *, mode: str) -> list[str]:
    """Every reason this config + mode cannot run on the local qwen_edit path (empty == runnable).

    Pure + CPU-only: unit tests assert each entry with no torch installed, and a refused config must
    never reach an import that needs one. EVERY applicable reason is collected -- this does not stop
    at the first, for the reason ``modal/entrypoint.py`` gives for the Modal gaps ("*Every gap is
    reported together rather than the first one*"): fixing one and re-running to discover the next
    is how a cheap check becomes an expensive loop.
    """
    out: list[str] = []
    fam = config.model.family
    if fam != FAMILY:
        out.append(
            f"model.family={fam!r}: this runner is the {FAMILY!r} local path. An ltx config routes "
            f"to signet_trainer.local.runner; h3 and wan have no local path -- {ROADMAP_ISSUE}"
        )
    if mode not in SUPPORTED_MODES:
        out.append(
            f"--mode {mode!r} is not supported on the local {FAMILY} path. The render needs "
            f"qwen_edit.render_checkpoint_band and qwen_edit.render_inputs, and NEITHER FIELD "
            f"EXISTS on QwenEditConfig -- SignetConfig is extra='forbid', so a config declaring "
            f"them does not even load. Both the Modal entrypoint and the Modal stage read them "
            f"through getattr for exactly that reason, and --mode sample is refused at $0 on Modal "
            f"too. The local arm lands in the same commit as the schema fields, not before "
            f"-- {ROADMAP_ISSUE}"
        )
    if config.offload.blocks_to_swap != 0:
        out.append(
            f"offload.blocks_to_swap={config.offload.blocks_to_swap}: the block-swap offloader is "
            f"never CONSTRUCTED on this family, on any path. BlockSwapOffloader is instantiated at "
            f"exactly three sites in this tree -- twice in modal/fns.py and once in "
            f"local/runner.py -- and all three are ltx, so a qwen_edit config setting this is "
            f"SILENTLY IGNORED on Modal today. Nothing is being taken away here; what is being "
            f"refused is a config block that promises something no code reads. Set "
            f"offload.blocks_to_swap: 0. If your card needs swapping on this family, that is a "
            f"MEASUREMENT first and a code change second -- {ROADMAP_ISSUE}"
        )
    if config.validation.in_loop_sampling:
        out.append(
            "validation.in_loop_sampling=true: qwen_edit training passes NO on_checkpoint callback "
            "on any path -- the Modal train stage omits it entirely and train_loop no-ops at None "
            "-- so in-loop sampling is unwired on Modal too and would silently do nothing here. "
            "Turn it off; render after training."
        )
    out.extend(common_refusals(config))

    # The two $0 gates the Modal entrypoint runs before it dispatches. Neither is a Modal question:
    # "can this validated config drive that stage at all?" and "has every module the stage imports
    # actually landed?" are equally true locally. Asked here, and reported in the SAME block as
    # everything above rather than as a separate abort.
    if fam == FAMILY and mode in QWEN_EDIT_STAGE_MODULES:
        out.extend(_qwen_edit_config_gaps(config, mode=mode))
        missing = qwen_edit_missing_stage_modules(mode, stage_modules=QWEN_EDIT_STAGE_MODULES)
        if missing:
            out.append(
                f"the qwen_edit {mode!r} stage imports {missing}, which do not exist in this tree. "
                f"Family #3 landed as several independent slices; land the module(s) named above, "
                f"then re-run this exact command."
            )
    if fam == FAMILY and mode == "preprocess":
        for name in ("vae_id", "text_encoder_id"):
            if getattr(config.model, name, None) is None:
                out.append(
                    f"model.{name} is unset: the pre-encode loads the Qwen-Image VAE and the "
                    f"Qwen2.5-VL text encoder (WITH its vision tower) as separate components and "
                    f"the stage requires both. Add it to the config's `model:` block."
                )
    return out


@dataclass
class LocalPaths:
    """Where every component and every directory this run touches actually lives."""

    transformer: Path                 # model.model_id -- the arch gate loads THIS
    pipeline_root: Path               # model.pipeline_root_id -- processor/ and scheduler/ live here
    text_encoder: Path | None         # preprocess only
    vae: Path | None                  # preprocess only
    metadata_path: Path | None        # preprocess only -- the manifest to walk
    precomputed_root: Path            # WRITTEN by preprocess, READ by train
    output_dir: Path                  # checkpoints land here (CheckpointManager root)


def resolve_paths(
    config: Any,
    weights_root: str | None,
    output_root: str,
    dataset_root: str | None = None,
    *,
    mode: str,
) -> LocalPaths:
    """Local path resolution -- the ONLY place the Modal recipe's Volume mounts are replaced.

    The component ids resolve exactly as on Modal (``WEIGHTS_DIR / id``) but against
    ``--weights-root``; absolute ids pass through untouched. ``data.metadata_path`` and
    ``data.preprocessed_data_root`` are bare ``str`` fields with no ``/dataset`` prefix validator,
    and the qwen entrypoint arm forwards both RAW (unlike the H3 arm, which normalises them against
    ``DATASET_DIR``), so a local path in either already works with NO new config key.

    Resolved PER MODE, deliberately. Train loads neither the text encoder nor the VAE -- it reads
    their output out of the precomputed root -- so demanding those two directories exist would
    refuse a box that correctly copied only the transformer. Requiring what a stage does not load is
    a false refusal, and a false refusal inside a gate is worse than no gate.

    Every join is ``pathlib``, so a config written with forward slashes resolves on Windows too.
    """
    def _resolve(ident: str, label: str) -> Path:
        p = Path(ident)
        if not p.is_absolute():
            if not weights_root:
                raise FileNotFoundError(
                    f"{label} {ident!r} is relative and no --weights-root was given. Pass "
                    "--weights-root <dir that holds your downloaded weights>, or use absolute "
                    "paths in the config."
                )
            p = Path(weights_root) / ident
        if not p.exists():
            raise FileNotFoundError(
                f"{label} not found at {p} -- download the weights locally first (see the "
                "'Local training (BETA)' README section for what to fetch)."
            )
        return p

    transformer = _resolve(config.model.model_id, "model.model_id")
    pipeline_root = _resolve(config.model.pipeline_root_id, "model.pipeline_root_id")
    text_encoder = vae = metadata_path = None
    precomputed_root = Path(config.data.preprocessed_data_root)

    if mode == "preprocess":
        text_encoder = _resolve(config.model.text_encoder_id, "model.text_encoder_id")
        vae = _resolve(config.model.vae_id, "model.vae_id")
        declared = Path(config.data.metadata_path)
        metadata_path = (
            declared if declared.is_absolute() or not dataset_root
            else Path(dataset_root) / declared
        )
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"data.metadata_path not found at {metadata_path} -- the pre-encode walks this "
                "JSONL manifest (one row per sample, media_path relative to the manifest's own "
                "parent). Control directories resolve against that same parent, which is what "
                "makes a config portable between this box and a container."
            )
    elif not precomputed_root.exists():
        raise FileNotFoundError(
            f"data.preprocessed_data_root not found at {precomputed_root} -- train consumes a "
            "PRE-ENCODED dataset. Run --mode preprocess against this same config first (that is "
            "what writes this directory), or point at any dir with the same layout."
        )
    return LocalPaths(
        transformer=transformer,
        pipeline_root=pipeline_root,
        text_encoder=text_encoder,
        vae=vae,
        metadata_path=metadata_path,
        precomputed_root=precomputed_root,
        output_dir=Path(output_root) / config.output_dir,
    )


def sample_count(paths: LocalPaths, mode: str) -> str:
    """How many samples this run will touch, counted FROM DISK -- or an honest "unreadable".

    Cheap and pre-approval: the manifest's non-blank lines for preprocess, the cached target latents
    for train. Deliberately not ``PrecomputedDataset`` (that needs torch, and the plan must print
    before the heavy-import boundary) and never a number derived from the config, which cannot know
    what is actually on disk.
    """
    try:
        if mode == "preprocess" and paths.metadata_path is not None:
            rows = sum(
                1
                for line in paths.metadata_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
            return f"{rows} manifest row(s)"
        cached = paths.precomputed_root / "qwen_edit_latents"
        if cached.is_dir():
            return f"{sum(1 for _ in cached.rglob('*.pt'))} cached sample(s)"
    except OSError:
        pass
    return "sample count unreadable"


def plan_text(
    config: Any,
    paths: LocalPaths,
    *,
    mode: str,
    vram_line: str,
    gate_device: str,
    quantize_stage_device: str | None,
    counted: str,
) -> str:
    """The pre-approval plan print -- every load-bearing number as ``name: value`` (typed-state).

    WORK, not money; see the module docstring for why there is no cost line and no ledger.
    """
    from signet_trainer.conditioning.qwen_edit_geometry import qwen_edit_packed_layout

    layout = qwen_edit_packed_layout(config.training_dims, config.qwen_edit)
    q, t = config.qwen_edit, config.training
    width, height = config.training_dims[0], config.training_dims[1]
    ceiling = (
        str(q.max_packed_rows)
        if q.max_packed_rows
        else "0 -> CEILING DISABLED (unmeasured on any card; this run is the measurement)"
    )
    lines = [
        "[signet-local] PLAN (nothing has run yet)",
        f"  family: {config.model.family}    mode: {mode}",
        f"  transformer:   {paths.transformer}",
        f"  pipeline_root: {paths.pipeline_root}",
    ]
    if mode == "preprocess":
        lines += [
            f"  text_encoder:  {paths.text_encoder}",
            f"  vae:           {paths.vae}",
            f"  manifest:      {paths.metadata_path}    ({counted})",
            f"  writes:        {paths.precomputed_root}",
        ]
    else:
        lines += [
            f"  data_root:     {paths.precomputed_root}    ({counted})",
            f"  output_dir:    {paths.output_dir}",
            f"  max_steps: {t.max_steps}    checkpoint_every: {t.checkpoint_every}    "
            f"keep_checkpoints: {t.keep_checkpoints}    seed: {t.seed}",
            f"  lora: rank {config.lora.rank} / alpha {config.lora.alpha} "
            f"(PEFT scale {config.lora.alpha / config.lora.rank:.1f})    "
            f"learning_rate: {t.learning_rate:g}    optimizer: {t.optimizer}",
            "  quantization: qfloat8 on the transformer (house recipe LOCK, not a config knob)",
            f"  caption_dropout_rate: {q.caption_dropout_rate:g}" + (
                "    (needs a text cache carrying the empty-caption pair; the reader guard "
                "refuses a pre-dropout root at train start, before the transformer load)"
                if q.caption_dropout_rate > 0
                else "    (OFF -- every step trains against its own caption)"
            ),
        ]
    lines += [
        f"  training_dims: {width}x{height}    control_slots: {q.control_slots}    "
        f"control_dirs: {list(getattr(q, 'control_dirs', ()))}",
        f"  packed rows: {layout.total} = target {layout.n_target_image} + control "
        f"{layout.n_control} ({layout.control_slots} slot(s) x {layout.per_slot}) + text "
        f"{layout.n_text}",
        f"  max_packed_rows: {ceiling}",
        # The two enforcement points denominate the ceiling DIFFERENTLY, and an operator who sets
        # max_packed_rows from one of them gets a different guard at the other. Stated rather than
        # reconciled: reconciling them changes a shipped money-safe check and is not this runner's
        # call. Printing both is what stops the number being read as one thing.
        f"    ^ the dry-run gate compares it against {layout.total} (layout.total, TEXT INCLUDED);",
        f"      the runtime packer compares it against "
        f"{layout.n_target_image + layout.n_control} (target + control, TEXT EXCLUDED). Those "
        f"differ by the {layout.n_text}-row text block; the dry-run one is the stricter.",
        f"  blocks_to_swap: {config.offload.blocks_to_swap} (offloader INERT on this family -- "
        f"refused at any other value)",
        f"  checkpoint_expected_minutes: {t.checkpoint_expected_minutes}    "
        f"backup.enabled: {config.backup.enabled}",
        f"  {vram_line}",
        f"  gate_device: {gate_device}    quantize staging: {quantize_stage_device or 'none'}",
        "  wall-clock: UNKNOWN on your hardware -- no s/it figure exists for qwen_edit on any card "
        "in this program. Report yours on issue #25.",
        "  no wall-clock budget: YOU are the watchdog. Nothing here stops a runaway run "
        "(checkpoint_expected_minutes is refused -- it is calibrated for Modal's retry semantics).",
        "  'done' means the checkpoint directory on your disk, written as each save returns. There "
        "is no commit step to skip and no atomic publish to wait for.",
    ]
    return "\n".join(lines)


def sdpa_line() -> str:
    """One line naming which SDPA backends torch will dispatch to -- read BEFORE any load.

    Not decoration. The joint attention matrix at this family's row counts is enormous and a MATH
    fallback materialises it: at ~8.4k packed rows over 24 heads that is gigabytes PER LAYER, so a
    build without a flash or memory-efficient kernel does not run slowly, it OOMs immediately. One
    line at second zero beats discovering it after a ~40 GiB load.
    """
    import torch  # noqa: PLC0415 -- called only past the heavy-import boundary

    backends = getattr(getattr(torch, "backends", None), "cuda", None)
    enabled: list[str] = []
    for name, probe in (
        ("flash", "flash_sdp_enabled"),
        ("mem_efficient", "mem_efficient_sdp_enabled"),
        ("math", "math_sdp_enabled"),
    ):
        try:
            if bool(getattr(backends, probe)()):
                enabled.append(name)
        except Exception:  # noqa: BLE001 -- an unprobeable backend is reported, never fatal
            continue
    warn = (
        ""
        if any(k in enabled for k in ("flash", "mem_efficient"))
        else "  <- WARNING: only the math fallback; it materialises the full attention matrix"
    )
    return f"sdpa: {enabled or ['unknown']}{warn}"


def measure_line(
    *,
    layout: Any,
    peak_gib: float,
    usable_gib: float,
    gate_device: str,
) -> str:
    """The one line an operator pastes into issue #25 -- and NEVER into a config.

    ``qwen_edit.max_packed_rows`` ships at 0 (ceiling disabled) because no MiB-per-row figure has
    been measured for Qwen-Image-Edit on any card in this program. The formula that turns
    measurements into a ceiling already exists (``conditioning/h3_geometry.max_packed_rows_for_
    budget``) and must be used rather than hand-computed -- but it needs a MARGINAL cost, and a
    marginal cost needs two runs and one lever. So one run cannot print a ceiling, and this line
    does not pretend to: it reports THIS rung and states exactly what the second one needs.

    ⛔ Nothing here writes ``max_packed_rows`` into a config. Setting it is the operator's call,
    which is what the field's own description says.

    ⚠ WHICH PEAK THIS IS. ``torch.cuda.max_memory_allocated()`` is reset immediately before the
    stage call, so this is the whole stage: the weight LOAD transient included. Without
    ``--gate-on-cpu`` that transient is the ~38 GiB bf16 arch-gate load and it can DOMINATE the
    training steady state -- in which case both rungs report the same number, the delta is zero and
    the ceiling is uncomputable. Two consequences, both stated rather than worked around: run both
    rungs with the SAME flags so the transient cancels, and read the steady-state figure off the
    ``VRAM peak ... GiB allocated`` line ``train/loop.py`` logs at EVERY checkpoint -- that one
    fires well after the optimizer has allocated its lazily-created 8-bit state and after gradients
    exist, which is the number the ceiling actually wants.
    """
    runtime_rows = layout.n_target_image + layout.n_control
    return "\n".join([
        f"[signet-local][measure] qwen_edit rung: control_slots={layout.control_slots} "
        f"packed_rows={layout.total} (runtime-denominated {runtime_rows}) "
        f"gate_device={gate_device}",
        f"[signet-local][measure]   stage peak {peak_gib:.2f} GiB allocated (INCLUDES the load "
        f"transient) | usable {usable_gib:.1f} GiB",
        "[signet-local][measure]   this is ONE rung. For a ceiling, run a second at a different "
        "qwen_edit.control_slots with the cache rebuilt to match and every other flag identical, "
        "then:",
        "[signet-local][measure]     mib_per_row = (peak_2 - peak_1) * 1024 / (rows_2 - rows_1)",
        "[signet-local][measure]     max_packed_rows_for_budget(usable_gib, resident_gib, "
        "mib_per_row)   # conditioning/h3_geometry.py -- never hand-compute it",
        "[signet-local][measure]   resident_gib is the steady-state figure from the loop's own "
        "per-checkpoint 'VRAM peak' line, not the stage peak above. Report the pair on issue #25; "
        "setting qwen_edit.max_packed_rows is YOUR call and nothing here writes it.",
    ])


def run(
    config_path: str,
    *,
    weights_root: str | None = None,
    output_root: str = ".",
    approve: bool = False,
    dry_run_only: bool = False,
    mode: str = "train",
    dataset_root: str | None = None,
    gate_on_cpu: bool = False,
    min_free_vram_gib: float = DEFAULT_MIN_FREE_VRAM_GIB,
) -> int:
    """Drive one local qwen_edit stage. Returns a process exit code (0 ok).

    The banner belongs to the CALLER: ``local/runner.run`` prints it unconditionally before it
    dispatches, so it is the first thing on stdout for every family and prints exactly once.

    ``FileNotFoundError`` is only ever turned into ``EXIT_REFUSED`` while ``preflight_done`` is
    False -- the contract ``local/runner.py`` documents, restated here because it is a property of
    each runner and not of the package. A bad config/weights/data path raised BEFORE approval is
    this beta's most likely first contact and deserves a clean, actionable line. The SAME exception
    raised AFTER approval -- a cached ``.pt`` vanishing hours into a run -- is a crash and must
    propagate with its traceback intact, because the traceback IS the bug report this beta asks
    for; ``local/runner.main`` turns that into ``EXIT_CRASHED``.
    """
    from signet_trainer.config.load import load_config  # local import: keeps the module top light

    preflight_done = False
    try:
        config = load_config(config_path)

        blockers = refusals(config, mode=mode)
        if blockers:
            print("[signet-local] REFUSED -- this config is outside the local-beta support matrix:")
            for blocker in blockers:
                print(f"  x {blocker}")
            return EXIT_REFUSED

        paths = resolve_paths(config, weights_root, output_root, dataset_root, mode=mode)

        # The same CPU-pure shape gate the Modal entrypoint runs -- free, and it catches config
        # errors before any weight touches memory. run_dryrun NEVER raises: it returns non-zero and
        # prints its reason to stderr, so the rc check IS the gate.
        from signet_trainer.dryrun.shapes import run_dryrun

        if run_dryrun(config) != 0:
            print("[signet-local] REFUSED -- dry-run shape gate FAILED (reason printed above); "
                  "nothing was loaded, nothing ran.")
            return EXIT_REFUSED
        print("[signet-local] dry-run shape gate PASSED (CPU, zero spend).")

        gate_device = "cpu" if gate_on_cpu else "cuda"
        quantize_stage_device = "cuda" if gate_on_cpu else None
        counted = sample_count(paths, mode)

        if dry_run_only:
            # The FREE preview -- refusals + shape gate + plan print, nothing else. It returns HERE,
            # before ``import torch``, the CUDA probe and the dependency probe below, so a laptop
            # still sees the plan instead of a false "REFUSED -- torch.cuda.is_available() is
            # False". (The dry-run gate above legitimately imports torch for CPU shape math -- torch
            # is a base dep repo-wide -- so what this pins is that no CUDA is PROBED, not that torch
            # goes unimported.)
            print(plan_text(
                config, paths, mode=mode,
                vram_line="vram: not probed (--dry-run-only, no CUDA context opened)",
                gate_device=gate_device, quantize_stage_device=quantize_stage_device,
                counted=counted,
            ))
            print("[signet-local] --dry-run-only: stopping before the approval gate. Nothing ran.")
            return 0

        import torch  # heavy imports start here, AFTER refusals + paths + dryrun + dry-run-only

        if not torch.cuda.is_available():
            print("[signet-local] REFUSED -- torch.cuda.is_available() is False; the local "
                  "qwen_edit path requires a CUDA GPU (the pre-encode loads its encoder and VAE to "
                  "cuda unconditionally, and training is qfloat8 on the card).")
            return EXIT_REFUSED

        # The cold-path dependency probe: the SAME set the Modal stage probes, reached THROUGH the
        # stage module rather than transcribed into a second list here, plus bitsandbytes for the
        # 8-bit optimizer (which the Modal image carries and a workstation may not).
        from signet_trainer.stages.qwen_edit import _qwen_edit_cold_path_probe

        try:
            _qwen_edit_cold_path_probe(f"signet-local:{mode}")
        except RuntimeError as exc:
            print(f"[signet-local] REFUSED -- {exc}")
            return EXIT_REFUSED
        if mode == "train":
            try:
                __import__("bitsandbytes")
            except ImportError:
                print("[signet-local] REFUSED -- required training dependency 'bitsandbytes' is "
                      "not importable (pip install bitsandbytes). The optimizer is adamw8bit and "
                      "there is no un-quantized fallback. Nothing was loaded.")
                return EXIT_REFUSED

        free_b, total_b = torch.cuda.mem_get_info()
        free_gib, total_gib = free_b / 2**30, total_b / 2**30
        vram_line = (
            f"vram: {free_gib:.1f} GiB free / {total_gib:.1f} GiB total    (usable for planning: "
            f"{total_gib - GPU_HEADROOM_GIB:.1f} GiB = total minus a {GPU_HEADROOM_GIB:g} GiB "
            f"printed headroom constant)    {sdpa_line()}"
        )
        if free_gib < min_free_vram_gib:
            print(
                f"[signet-local] REFUSED -- only {free_gib:.1f} GiB of VRAM is FREE right now, "
                f"below --min-free-vram-gib {min_free_vram_gib:g} ({total_gib:.1f} GiB total). "
                f"Something else is holding this card, and a run started now would OOM after the "
                f"load rather than before it. Free the card, or lower the floor if you know what "
                f"else is resident."
            )
            return EXIT_REFUSED
        print(plan_text(
            config, paths, mode=mode, vram_line=vram_line, gate_device=gate_device,
            quantize_stage_device=quantize_stage_device, counted=counted,
        ))

        # The approval gate -- the Modal entrypoint's discipline, minus the money. Same shape as
        # ``local/runner.py``; only the sentence differs, because nothing here is metered.
        if not approve:
            try:
                answer = input(
                    "[signet-local] Type 'approved' to start this UNTESTED local run: "
                ).strip()
            except EOFError:
                answer = ""
            if answer.lower() != "approved":
                print("[signet-local] not approved -- aborting, nothing ran.")
                return EXIT_NOT_APPROVED

        # Everything above is preflight -- a FileNotFoundError there means a bad config/path and
        # gets the friendly REFUSED line below. Everything below loads weights; a FileNotFoundError
        # there is a crash and must propagate.
        preflight_done = True

        from signet_trainer.data.source_keys import PRECOMPUTED_SOURCE_OUTPUT_KEYS
        from signet_trainer.prep.manifest import _h3_manifest_rows, _h3_open_reference_image
        from signet_trainer.stages.qwen_edit import (
            QwenEditRoots,
            _noop,
            _qwen_edit_output_rel,
            run_qwen_edit_preprocess,
            run_qwen_edit_train,
        )

        # The three roots the Volume mounts used to be. ``weights`` is the only one the stage
        # composes component paths under; ``dataset`` and ``checkpoints`` are the parents of what it
        # reads and writes. ``weights_root`` may be None when every id in the config is absolute --
        # resolve_paths already proved each one exists, so the joins below are inert in that case.
        roots = QwenEditRoots(
            weights=Path(weights_root or "."),
            dataset=Path(dataset_root) if dataset_root else paths.precomputed_root.parent,
            checkpoints=Path(output_root),
        )

        if mode == "preprocess":
            # Threaded through the SAME builder the Modal entrypoint uses, so the seventeen values
            # cannot drift between the two paths. Only the two PATHS are overridden, and only with
            # what resolve_paths already proved: it honoured --dataset-root and checked existence.
            params = qwen_edit_encode_params(config)
            params["metadata_path"] = str(paths.metadata_path)
            params["output_dir"] = str(paths.precomputed_root)
            summary = run_qwen_edit_preprocess(
                roots=roots,
                manifest_rows=_h3_manifest_rows,
                open_image=_h3_open_reference_image,
                qwen_output_rel=_qwen_edit_output_rel,
                commit=_noop,
                gate_device=gate_device,
                **params,
            )
            print(f"[signet-local] DONE -- {summary}")
        else:
            # Bracketed so the peak below is THIS stage's rather than whatever was on the card
            # before it. See measure_line() for what the number does and does not include.
            torch.cuda.reset_peak_memory_stats()
            run_qwen_edit_train(
                config,
                roots=roots,
                source_output_keys=PRECOMPUTED_SOURCE_OUTPUT_KEYS,
                checkpoints_vol=None,   # the documented off-Modal case (train/loop.py guards it)
                commit=_noop,
                gate_device=gate_device,
                quantize_stage_device=quantize_stage_device,
            )
            from signet_trainer.conditioning.qwen_edit_geometry import qwen_edit_packed_layout

            print(measure_line(
                layout=qwen_edit_packed_layout(config.training_dims, config.qwen_edit),
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                usable_gib=total_gib - GPU_HEADROOM_GIB,
                gate_device=gate_device,
            ))
            print(
                f"[signet-local] DONE -- checkpoints under {paths.output_dir}. The loop logged a "
                f"VRAM peak line at every checkpoint; the recipe for turning those into a "
                f"max_packed_rows figure is in the README's local section, and the number is YOURS "
                f"to set -- nothing here writes it into a config."
            )
        print(
            "[signet-local] This was a BETA/UNTESTED path: please report how it went (good or "
            "bad): https://github.com/alvdansen/signet-trainer/issues"
        )
        return 0
    except FileNotFoundError as exc:
        if preflight_done:
            # Post-approval: a crash, not a config problem -- propagate the traceback (main() turns
            # this into EXIT_CRASHED); never relabel it REFUSED.
            raise
        print(f"[signet-local] REFUSED -- {exc}", file=sys.stderr)
        return EXIT_REFUSED
