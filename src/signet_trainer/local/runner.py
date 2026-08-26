"""The local LTX training runner -- BETA / UNTESTED (see package docstring).

Mirrors the Modal ``train`` arm's validated sequence (``modal/fns.py``) with local paths and
``checkpoints_vol=None``:

    load config -> REFUSALS (unsupported surface fails loud, never half-runs)
      -> resolve local paths (weights / data / output -- existence-checked BEFORE any load)
      -> dry-run shape gate (the same ``signet-dryrun`` CPU gate)
      -> BETA banner + plan print -> explicit approve gate (``--approve`` or interactive)
      -> load components -> 6-check architecture validation gate -> free Gemma (two-phase VRAM)
      -> adapter obtain (reuse the gate's roundtrip-proved adapter -- no double-inject)
      -> block-swap offloader (``offload.blocks_to_swap``, the <80 GB enabling knob)
      -> PrecomputedDataset -> optimizer/scheduler/schedule -> CheckpointManager
      -> ``train_loop(..., checkpoints_vol=None)``

Module top stays STDLIB + config-loader light so the refusal/plan logic is unit-testable on
CPU with no torch/ltx_core installed. Heavy imports live inside :func:`run`.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from signet_trainer.local import (
    BETA_BANNER,
    DEFAULT_MIN_FREE_VRAM_GIB,
    LOCAL_RUNNERS_BY_FAMILY,
    ROADMAP_ISSUE,
)

#: The support matrix the refusal gate enforces. A loud refusal beats a silent half-run.
SUPPORTED_FAMILY = "ltx"
SUPPORTED_CONDITIONING_MODES = ("none", "single_frame", "multi_frame")

#: The ONE ``--mode`` this family's local path serves. LTX pre-encoding is still a roadmap item and
#: there is no local LTX sample arm, so any other mode is refused BY NAME rather than ignored --
#: ``--mode`` is a shared flag on one parser (there is one local CLI, not one per family) and a flag
#: a family cannot honour must say so.
SUPPORTED_MODE = "train"

#: Exit codes (contract, mirrors the watcher convention of distinct terminal codes).
EXIT_REFUSED = 2
EXIT_NOT_APPROVED = 3
# Issue #30 finding #4: a FileNotFoundError raised AFTER the approval gate is a crash mid-run, not
# a config/path problem -- it must never be relabelled EXIT_REFUSED. This is the interpreter's own
# default exit status for an uncaught exception; naming it here makes it a documented contract
# like the other two codes rather than an accident of not catching anything.
EXIT_CRASHED = 1


def common_refusals(config: Any) -> list[str]:
    """Reasons that hold for EVERY family's local path, so no family restates them.

    Three knobs whose Modal semantics simply do not exist off Modal. Each was found the same
    way (issue #30 findings #3 and #6): the field parses, the run proceeds, and the behaviour it
    promises never happens -- the silently-ignored-config-block class the schema doctrine
    forbids. They live here rather than inside one family's ``refusals()`` because the second
    family would otherwise copy the reasoning, and a copied refusal is one that drifts.

    Called FIRST by ``run()``, before the family dispatch, so a config whose family has no local
    path at all still gets every other applicable line instead of a bare 'unsupported family'.

    Pure + CPU-only like every refusal here: unit tests assert each one with no torch installed,
    and a refused config must never reach an import that needs it.
    """
    out: list[str] = []
    if getattr(config.conditioning, "frozen_adapter_path", None):
        out.append(
            "conditioning.frozen_adapter_path is set: frozen-adapter stacking is not wired on "
            f"the local path yet -- {ROADMAP_ISSUE}"
        )
    # Issue #30 finding #3: checkpoint_expected_minutes is a MODAL-calibrated liveness deadline
    # (train/loop.py's watchdog assumes the Modal `train()` F9-retry can resume in-dir after a
    # trip). The local runner never retries -- a config copied from a Modal campaign (e.g. the
    # README's own ltx23_lora.example.yaml, where max_steps < checkpoint_every so NO in-run
    # checkpoint ever commits) deterministically kills an otherwise-healthy run with no recovery.
    if getattr(config.training, "checkpoint_expected_minutes", None) is not None:
        out.append(
            f"training.checkpoint_expected_minutes={config.training.checkpoint_expected_minutes!r} "
            "is set: this liveness deadline is calibrated for Modal's retry semantics, which the "
            "local runner does not have -- an armed deadline that trips before the first in-run "
            "checkpoint commits kills a healthy run with no way to resume. Unset it (or ensure "
            "checkpoint_every << max_steps) for local runs."
        )
    # Issue #30 finding #6: BackupConfig promises "ALL backup activity is gated on this", but the
    # only implementation enumerates the Modal checkpoints Volume -- a local run's checkpoints live
    # on the workstation disk and are never seen. Silently passing this is the exact
    # silently-ignored-config-block class the multi_frame refusal above already forbids.
    if getattr(config.backup, "enabled", False):
        out.append(
            "backup.enabled=true: checkpoint backup mirrors the Modal checkpoints Volume ONLY -- "
            "a local run's checkpoints are never enumerated, so even `--mode backup` would report "
            "success while mirroring nothing. Disable backup for local runs (mirror your "
            "checkpoints manually if you need an off-disk copy)."
        )
    return out


def refusals(config: Any) -> list[str]:
    """Every reason this config cannot run on the local-beta path (empty == runnable).

    Pure + CPU-only on purpose: unit tests assert each refusal without torch installed.
    """
    out: list[str] = []
    fam = config.model.family
    if fam != SUPPORTED_FAMILY:
        out.append(
            f"model.family={fam!r}: local beta supports ONLY the {SUPPORTED_FAMILY!r} family. "
            f"The h3/qwen local paths are roadmap items -- {ROADMAP_ISSUE}"
        )
    # issue #53 (LTX25_STAGE1_DESIGN.md) -- a loud pointer to Stage 3, not a silent half-run. Stage
    # 1 is Modal-only (ltx25_gpu_image / ltx25_train); this module still imports the UNMODIFIED
    # load_ltxv_components / run_validation_gate (2.3-only: EXPECTED_* constants, the 6-check gate)
    # and would otherwise load a split-layout 2.5 checkpoint through the wrong loader and arch gate.
    # A PLAIN `if`, not `elif` off the family check above: `fam != SUPPORTED_FAMILY` (e.g. a
    # family="h3" config) must not swallow this refusal -- refusals() collects every applicable
    # reason, it does not stop at the first (test_refusal_survives_alongside_family_refusal).
    # `family == SUPPORTED_FAMILY` already passed for a 2.5 config on its own (family stays "ltx"
    # for both generations, LTX25_STAGE1_DESIGN.md §0) -- so without this check a 2.5 config would
    # sail past every refusal above and crash cryptically deep inside a multi-GB load, on the
    # operator's own workstation. `getattr(..., "2.3")` is defensive only: the field always
    # exists post-Stage-1; the default keeps this refusal inert for a config from before this
    # field existed.
    if getattr(config.model, "ltx_generation", "2.3") != "2.3":
        out.append(
            f"model.ltx_generation={config.model.ltx_generation!r}: local beta supports ONLY "
            "ltx_generation '2.3'. LTX-2.5 Stage 1 is Modal-only (ltx25_gpu_image / ltx25_train) "
            "-- the local runner still imports the UNMODIFIED, 2.3-only load_ltxv_components / "
            "run_validation_gate and would otherwise load a split-layout 2.5 checkpoint through "
            "the wrong loader and arch gate. Local LTX-2.5 support is Stage 3 (48GB-class "
            f"workstations, likely int8-quanto/deep-swap territory) -- {ROADMAP_ISSUE} / issue #53."
        )
    mode = config.conditioning.mode
    if mode not in SUPPORTED_CONDITIONING_MODES:
        out.append(
            f"conditioning.mode={mode!r}: local beta supports {SUPPORTED_CONDITIONING_MODES}. "
            f"ic_lora/inpaint/audio_to_video need their 3-source dataset + preflight discipline "
            f"ported (and tested) -- {ROADMAP_ISSUE}"
        )
    if config.validation.in_loop_sampling:
        out.append(
            "validation.in_loop_sampling=true: the in-loop sampler needs the two-phase cached-"
            "embeddings dance (Gemma pre-encode before the free) which is untested locally. Turn "
            f"it off for local runs; sample after training instead -- {ROADMAP_ISSUE}"
        )
    if mode == "multi_frame" and getattr(config.conditioning, "conditioning_items", None):
        # WR-04 parity with the Modal arm (fns.py): items are SAMPLE-only -- training
        # self-conditions (MultiFrameStrategy samples its own keyframes) and would silently
        # ignore them, the exact silently-ignored-config-block class the schema doctrine forbids.
        out.append(
            "conditioning_items are sample-only for multi_frame training (WR-04): training "
            "self-conditions and would silently ignore them. Remove conditioning_items from the "
            "training config (keyframe items belong in the sample config)."
        )
    # The family-agnostic reasons, appended so every applicable line is reported together --
    # refusals() collects every reason, it does not stop at the first.
    out.extend(common_refusals(config))
    return out


@dataclass
class LocalPaths:
    checkpoint_path: Path       # base model .safetensors
    text_encoder_path: Path     # Gemma dir
    data_root: Path             # pre-encoded dataset root (PrecomputedDataset layout)
    output_dir: Path            # checkpoints land here (CheckpointManager root)


def resolve_paths(config: Any, weights_root: str | None, output_root: str) -> LocalPaths:
    """Local path resolution -- the ONLY place the Modal recipe's Volume mounts are replaced.

    ``model.model_id`` / ``model.text_encoder_id`` resolve exactly as on Modal
    (``WEIGHTS_DIR / id``) but against ``--weights-root``; absolute ids pass through untouched.
    Existence is checked HERE, before any GPU/model work, with actionable messages.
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

    # Weights first (the "what do I download" flow), data root second, output last.
    checkpoint_path = _resolve(config.model.model_id, "model.model_id")
    text_encoder_path = _resolve(config.model.text_encoder_id, "model.text_encoder_id")
    data_root = Path(config.data.preprocessed_data_root)
    if not data_root.exists():
        raise FileNotFoundError(
            f"data.preprocessed_data_root not found at {data_root} -- the local runner consumes a "
            "PRE-ENCODED dataset (the PrecomputedDataset layout). Local pre-encoding is a roadmap "
            f"item ({ROADMAP_ISSUE}); today, encode via the gated Modal preprocess and "
            "`modal volume get` the result, or point at any dir with the same layout."
        )
    return LocalPaths(
        checkpoint_path=checkpoint_path,
        text_encoder_path=text_encoder_path,
        data_root=data_root,
        output_dir=Path(output_root) / config.output_dir,
    )


def plan_text(config: Any, paths: LocalPaths, vram_line: str) -> str:
    """The pre-approval plan print -- every load-bearing number as ``name: value`` (typed-state)."""
    t = config.training
    return (
        "[signet-local] PLAN (nothing has run yet)\n"
        f"  family: {config.model.family}    conditioning.mode: {config.conditioning.mode}\n"
        f"  model: {paths.checkpoint_path}\n"
        f"  text_encoder: {paths.text_encoder_path}\n"
        f"  data_root: {paths.data_root}\n"
        f"  output_dir: {paths.output_dir}\n"
        f"  max_steps: {t.max_steps}    checkpoint_every: {t.checkpoint_every}    "
        f"keep_checkpoints: {t.keep_checkpoints}\n"
        f"  lora: rank {config.lora.rank} / alpha {config.lora.alpha}    "
        f"blocks_to_swap: {config.offload.blocks_to_swap}\n"
        # Issue #30 findings #3 / #6: print both knobs even at their off-defaults -- plan_text
        # already claims to print every load-bearing value, and these two are refused (never
        # reach this print armed) precisely because they were previously silently unhonoured.
        f"  checkpoint_expected_minutes: {t.checkpoint_expected_minutes}    "
        f"backup.enabled: {config.backup.enabled}\n"
        f"  {vram_line}\n"
        "  wall-clock: UNKNOWN on your hardware (no local s/it measurements exist yet -- that is "
        "what the beta label means; please report yours on the issue tracker)."
    )


def run(
    config_path: str,
    *,
    weights_root: str | None = None,
    output_root: str = ".",
    approve: bool = False,
    dry_run_only: bool = False,
    mode: str = SUPPORTED_MODE,
    dataset_root: str | None = None,
    gate_on_cpu: bool = False,
    min_free_vram_gib: float = DEFAULT_MIN_FREE_VRAM_GIB,
) -> int:
    """Drive one local run: dispatch on ``model.family``, then the ltx path. Exit code (0 ok).

    ``mode`` / ``dataset_root`` / ``gate_on_cpu`` / ``min_free_vram_gib`` are the SHARED CLI's
    flags. This function is also the dispatcher, so it accepts all of them and forwards them to
    whichever family owns the config. The ltx path itself honours only ``mode`` (and refuses
    anything but ``train``); the other three are qwen_edit's and are inert here rather than
    silently accepted -- an ltx config that passes them changes nothing and says nothing, which is
    correct, because they describe a residency plan this family's loader does not have.

    Issue #30 finding #4: ``FileNotFoundError`` is only ever turned into ``EXIT_REFUSED`` while
    ``preflight_done`` is False. A bad config/weights/data path raised BEFORE approval is this
    beta's most likely first contact -- a clean, actionable line, not a traceback. The SAME
    exception raised AFTER approval (a dataset ``.pt`` vanishing 6h into a run, a typo'd
    ``init_adapter_path``) is a crash, not a config problem, and must propagate with its
    traceback intact -- the beta's whole contract is "file the bug report", and a swallowed
    traceback is the report.
    """
    from signet_trainer.config.load import load_config  # local import: keeps module top light

    print(BETA_BANNER)
    preflight_done = False
    try:
        config = load_config(config_path)

        # ── FAMILY DISPATCH ──────────────────────────────────────────────────────────────────────
        # HERE, and not in ``main()``: ``main()`` never loads a config (it parses argv and calls
        # ``run``), so a dispatch up there would have to load one -- which moves a bad --config path
        # from EXIT_REFUSED (a clean line, below) to EXIT_CRASHED, prints the banner after the
        # failure instead of before it, and breaks the monkeypatched-``run`` test that drives
        # ``main(["--config", "whatever.yaml"])`` against a file that does not exist.
        #
        # ``common_refusals`` runs BEFORE the dispatch so an unroutable family still reports every
        # other applicable line: refusals() collects every reason, it does not stop at the first,
        # and that property must not be lost just because the family is the first thing checked.
        target = LOCAL_RUNNERS_BY_FAMILY.get(config.model.family)
        if target is None:
            blockers = [
                f"model.family={config.model.family!r}: there is no local runner for this family. "
                f"Local paths exist for {sorted(LOCAL_RUNNERS_BY_FAMILY)}; h3 and wan are roadmap "
                f"items -- {ROADMAP_ISSUE}",
                *common_refusals(config),
            ]
            print("[signet-local] REFUSED -- this config is outside the local-beta support matrix:")
            for b in blockers:
                print(f"  x {b}")
            return EXIT_REFUSED
        if target != __name__:
            # The family owns the rest, including its OWN preflight_done split and exit codes. It
            # re-loads the config from the same path rather than taking the object: that keeps each
            # family's ``run()`` callable on its own (which is how the tests drive them) and keeps
            # one loader call per runner instead of a half-initialised handoff.
            import importlib

            return importlib.import_module(target).run(
                config_path,
                weights_root=weights_root,
                output_root=output_root,
                approve=approve,
                dry_run_only=dry_run_only,
                mode=mode,
                dataset_root=dataset_root,
                gate_on_cpu=gate_on_cpu,
                min_free_vram_gib=min_free_vram_gib,
            )

        blockers = refusals(config)
        if mode != SUPPORTED_MODE:
            blockers.append(
                f"--mode {mode!r}: the local ltx path serves --mode {SUPPORTED_MODE!r} only. Local "
                f"pre-encoding is a roadmap item (encode via the gated Modal preprocess and "
                f"`modal volume get` the result), and there is no local ltx sample arm at all "
                f"-- {ROADMAP_ISSUE}"
            )
        if blockers:
            print("[signet-local] REFUSED -- this config is outside the local-beta support matrix:")
            for b in blockers:
                print(f"  x {b}")
            return EXIT_REFUSED

        paths = resolve_paths(config, weights_root, output_root)

        # The same CPU-pure shape gate the Modal entrypoint runs (CONF-03) -- free, catches config
        # errors before any weight touches memory. run_dryrun NEVER raises: it returns non-zero and
        # prints its reason to stderr, so the rc check IS the gate (parity-review blocker, 2026-08-11).
        from signet_trainer.dryrun.shapes import run_dryrun

        if run_dryrun(config) != 0:
            print("[signet-local] REFUSED -- dry-run shape gate FAILED (reason printed above); "
                  "nothing was loaded, nothing ran.")
            return EXIT_REFUSED
        print("[signet-local] dry-run shape gate PASSED (CPU, zero spend).")

        if dry_run_only:
            # Issue #30 finding #2: --dry-run-only is documented (README + --help) as the FREE
            # preview -- refusals + shape gate + plan print, nothing else. It must return HERE,
            # before `import torch`, the CUDA probe and the cold-path dep probe below, so a laptop
            # (or a GPU box that hasn't installed the pinned LTX-2 stack yet) can still see the
            # plan instead of a false "REFUSED -- torch.cuda.is_available() is False".
            print(plan_text(
                config, paths, "vram: not probed (--dry-run-only, no CUDA context opened)"
            ))
            print("[signet-local] --dry-run-only: stopping before the approval gate. Nothing ran.")
            return 0

        import torch  # heavy imports start here, AFTER refusals + path checks + dryrun + dry-run-only

        if not torch.cuda.is_available():
            print("[signet-local] REFUSED -- torch.cuda.is_available() is False; local training "
                  "requires a CUDA GPU.")
            return EXIT_REFUSED
        # Cold-path dependency probe (parity review): surface a missing training dep NOW, with an
        # install hint -- not after the user approves and the 22B spends 20 minutes loading.
        for dep, hint in (("peft", "pip install 'peft>=0.14'"),
                          ("bitsandbytes", "pip install bitsandbytes"),
                          ("ltx_trainer", "see README 'Model weights' + the pinned LTX-2 install"),):
            try:
                __import__(dep)
            except ImportError:
                print(f"[signet-local] REFUSED -- required training dependency {dep!r} is not "
                      f"importable ({hint}). Nothing was loaded.")
                return EXIT_REFUSED
        free_b, total_b = torch.cuda.mem_get_info()
        free_gib, total_gib = free_b / 2**30, total_b / 2**30
        vram_line = (
            f"vram: {free_gib:.1f} GiB free / {total_gib:.1f} GiB total"
            f"    (Modal reference point: the 22B peaked at 62.8 GiB at blocks_to_swap=16 on an "
            f"A100-80GB; smaller cards need DEEPER swap and are UNMEASURED)"
        )
        print(plan_text(config, paths, vram_line))
        if config.offload.blocks_to_swap == 0 and total_gib < 70:
            print(
                "[signet-local] WARNING: blocks_to_swap is 0 and this card has "
                f"{total_gib:.0f} GiB -- the 22B will almost certainly OOM. Raise offload."
                "blocks_to_swap in the config (a Tier-2 knob: your call, not a silent default)."
            )

        # The approval gate -- same discipline as the Modal entrypoint (the meter here is your
        # wall-clock + electricity + an UNTESTED path, not dollars; the pause is still earned).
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

        # Issue #30 finding #4: everything above is "preflight" -- a FileNotFoundError there means
        # a bad config/path and gets the friendly REFUSED line below. Everything below actually
        # loads weights and trains; a FileNotFoundError there is a crash and must propagate.
        preflight_done = True

        # -- From here: the Modal train arm's sequence, verbatim in structure ----------------------
        import gc

        from signet_trainer.data.precomputed import PrecomputedDataset
        from signet_trainer.models.loader import load_ltxv_components
        from signet_trainer.offload.block_swap import BlockSwapOffloader
        from signet_trainer.train.checkpoint import CheckpointManager
        from signet_trainer.train.flow_match import FlowMatchingSchedule
        from signet_trainer.train.loop import (
            build_optimizer,
            build_scheduler,
            should_warm_start,
            train_loop,
        )
        from signet_trainer.train.validate_gate import run_validation_gate

        device = "cuda"
        components = load_ltxv_components(
            checkpoint_path=str(paths.checkpoint_path),
            text_encoder_path=str(paths.text_encoder_path),
            device=device,
            with_video_vae_decoder=False,  # in-loop sampling is refused above -- decoder never loads
        )

        passed, results, gate_adapter = run_validation_gate(
            components, config, checkpoint_path=str(paths.checkpoint_path), device=device
        )
        for r in results:
            gate = " [HARD GATE]" if r.hard_gate else ""
            print(f"[signet-local][gate] {r.name}: {r.status} -- {r.message} ({r.duration_s}s){gate}")
        if not passed:
            failed = [r.name for r in results if r.status != "PASS"]
            raise RuntimeError(
                f"[signet-local] architecture validation gate FAILED ({failed}) -- aborting before "
                "training (the same 6-check gate the Modal path runs)."
            )

        # Two-phase VRAM discipline (06-09 carry-forward): Gemma is needed only by the gate; the loop
        # reads precomputed conditions. Null the attr AND drop the local so assign=True storage frees.
        _text_encoder = getattr(components, "text_encoder", None)
        if _text_encoder is not None:
            components.text_encoder = None
            del _text_encoder
            gc.collect()
            torch.cuda.empty_cache()
            print(
                "[signet-local] freed Gemma after the gate (two-phase VRAM discipline); cuda "
                f"allocated={torch.cuda.memory_allocated() / 2**30:.2f} GiB."
            )

        # Adapter obtain WITHOUT double-injecting (03-07): reuse the gate's roundtrip-proved adapter
        # on the Open-Q1 default; build + inject fresh only on the use_builder branch.
        forward_check = next((r for r in results if r.name == "check_forward_pass"), None)
        use_builder = bool(
            forward_check is not None and forward_check.details.get("open_q1") == "use_builder"
        )
        if use_builder:
            from ltx_trainer.model_builder import LTXModelConfigurator, SingleGPUModelBuilder
            from ltx_trainer.model_loader import LTXV_MODEL_COMFY_RENAMING_MAP

            from signet_trainer.lora.peft import P1_FF_LORA_TARGETS, build_lora_config, inject_lora

            base_transformer = SingleGPUModelBuilder(
                model_path=str(paths.checkpoint_path),
                configurator=LTXModelConfigurator(),
                renaming_map=LTXV_MODEL_COMFY_RENAMING_MAP,
            ).build()
            lora_config = build_lora_config(
                rank=config.lora.rank,
                alpha=config.lora.alpha,
                dropout=config.lora.dropout,
                targets=config.lora.target_modules or P1_FF_LORA_TARGETS,
            )
            model = inject_lora(
                base_transformer,
                lora_config,
                gradient_checkpointing=config.training.gradient_checkpointing,
            )
        else:
            base_transformer = components.transformer
            if gate_adapter is None:
                raise RuntimeError(
                    "[signet-local] validation gate passed but returned no injected adapter -- "
                    "expected the check #5 PEFT model to reuse (03-07 double-inject fix)."
                )
            # AUDIT #34 direction 2 belt-and-braces -- mirrors the Modal train() assertion: the gate's
            # check #5 built this adapter's dropout from config.lora.dropout too, so assert the two
            # agree before the training loop starts rather than silently training at the wrong dropout.
            gate_dropout = gate_adapter.peft_config["default"].lora_dropout
            if gate_dropout != config.lora.dropout:
                raise RuntimeError(
                    f"[signet-local] gate_adapter.lora_dropout ({gate_dropout}) != config.lora.dropout "
                    f"({config.lora.dropout}) -- the reused adapter does not match the approved config; "
                    "aborting before the training loop starts (AUDIT #34 direction 2)."
                )
            model = gate_adapter
            model.zero_grad(set_to_none=True)

        block_list = None
        for attr in ("transformer_blocks", "blocks"):
            block_list = getattr(base_transformer, attr, None)
            if block_list is not None:
                break
        if block_list is None:
            raise RuntimeError(
                "[signet-local] could not locate the transformer block ModuleList "
                "(tried .transformer_blocks / .blocks) -- required for the offloader."
            )
        BlockSwapOffloader(
            block_list,
            blocks_to_swap=config.offload.blocks_to_swap,
            device=torch.device(device),
        )

        dataset = PrecomputedDataset(str(paths.data_root))

        ckpt_manager = CheckpointManager(paths.output_dir, keep_n=config.training.keep_checkpoints)

        if should_warm_start(
            ckpt_manager.find_latest() is not None, config.training.init_adapter_path
        ):
            from signet_trainer.lora.peft import load_adapter_into

            init_dir = Path(output_root) / config.training.init_adapter_path
            load_adapter_into(model, init_dir)
            print(f"[signet-local][chain] warm-started from {init_dir} (fresh optimizer, step 0).")

        optimizer = build_optimizer(model, config)
        scheduler = build_scheduler(optimizer, config, total_steps=config.training.max_steps)
        schedule = FlowMatchingSchedule(
            uniform_prob=config.training.uniform_prob, std=config.training.timestep_std
        )

        final_step = train_loop(
            model,
            dataset,
            optimizer,
            scheduler,
            schedule,
            ckpt_manager,
            config,
            None,  # checkpoints_vol=None -- the documented off-Modal case; saves are plain local dirs
            on_checkpoint=None,
        )
        print(
            f"[signet-local] DONE -- reached step {final_step}; checkpoints under {paths.output_dir}. "
            f"This was a BETA/UNTESTED path: please report how it went (good or bad): "
            "https://github.com/alvdansen/signet-trainer/issues"
        )
        return 0
    except FileNotFoundError as exc:
        if preflight_done:
            # Post-approval: a crash, not a config problem (issue #30 finding #4) -- propagate the
            # traceback (main() turns this into EXIT_CRASHED); never relabel it REFUSED.
            raise
        print(f"[signet-local] REFUSED -- {exc}", file=sys.stderr)
        return EXIT_REFUSED


def main(argv: list[str] | None = None) -> int:
    import argparse
    import logging
    import os

    # Issue #30 finding #1: main() is the process owner and the ONLY entry point that may install
    # a logging handler -- library modules (train/loop.py's VRAM gauge, train/checkpoint.py's
    # save/resume/prune lines) correctly call logger.info and must never call basicConfig
    # themselves. Without a handler here every one of those lines is silently dropped for the
    # whole multi-hour run: a wedged run and a slow one print identically (nothing), and the
    # resume-vs-cold-start line -- the single most consequential fact after a Ctrl-C -- goes with
    # it. SIGNET_LOG_LEVEL lets an operator raise/lower verbosity without touching source.
    logging.basicConfig(
        level=os.environ.get("SIGNET_LOG_LEVEL", "INFO").strip().upper(),
        format="[signet-local] %(message)s",
        stream=sys.stdout,
    )

    # Beta users run bare `python` on stock Windows consoles (cp1252) -- the WIDER repo assumes
    # PYTHONUTF8=1, so shield this entry point rather than crash on the first unicode print from
    # a shared module (errors="replace": degrade a glyph, never the run).
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    ap = argparse.ArgumentParser(
        prog="python -m signet_trainer.local",
        description="Local (off-Modal) LoRA training -- BETA / UNTESTED. The family in the config "
                    "picks the runner (ltx / qwen_edit). See issue #25.",
    )
    ap.add_argument("--config", required=True, help="run config YAML (same schema as Modal runs)")
    ap.add_argument("--weights-root", default=None,
                    help="dir holding the downloaded weights; model.model_id / text_encoder_id "
                         "resolve relative to it (absolute config paths bypass it)")
    ap.add_argument("--output-root", default=".",
                    help="checkpoints land under <output-root>/<config.output_dir> (default: cwd)")
    ap.add_argument("--approve", action="store_true",
                    help="skip the interactive approval prompt (the gate discipline still prints "
                         "the full plan first)")
    ap.add_argument("--dry-run-only", action="store_true",
                    help="stop after the refusal gate + shape gate + plan print; run nothing")
    # ⚠ THIS --mode IS THE LOCAL CLI'S, AND IT IS NOT THE MODAL ONE. modal/entrypoint.py's mode set
    # is pinned at six by two structural tests (tests/test_skill_entrypoint_coverage.py and
    # tests/test_h3_entrypoint_gate.py); both AST-parse modal/entrypoint.py and neither reads this
    # file, so adding a mode here cannot widen that set. The WORD is deliberately reused rather
    # than invented ("--stage"): one vocabulary across both paths beats two that mean the same
    # thing. Default `train` so every #26-era invocation in the README keeps working unchanged.
    # ``sample`` IS an accepted value even though no family runs it locally: it parses so the
    # family's own refusal can explain WHY (on qwen_edit the render needs two QwenEditConfig fields
    # that do not exist yet -- a declared gap on Modal too). An argparse "invalid choice" would tell
    # the operator the flag is wrong when the flag is right and the feature is not built.
    ap.add_argument("--mode", default=SUPPORTED_MODE, choices=("preprocess", "train", "sample"),
                    help="which stage to run (default: train). qwen_edit serves preprocess and "
                         "train; ltx serves train only; sample has no local arm on any family and "
                         "is refused with the reason.")
    ap.add_argument("--dataset-root", default=None,
                    help="base for RELATIVE dataset paths (qwen_edit); defaults to the manifest's "
                         "own parent, matching how the stage resolves control dirs")
    ap.add_argument("--gate-on-cpu", action="store_true",
                    help="qwen_edit: run the architecture gate on the CPU and stage the qfloat8 "
                         "quantization block-by-block through the GPU. Trades ~38 GiB of host RAM "
                         "for keeping the bf16 load off a shared card; the gate runs no forward "
                         "pass, so it costs nothing else. Training still runs on the GPU.")
    ap.add_argument("--min-free-vram-gib", type=float, default=DEFAULT_MIN_FREE_VRAM_GIB,
                    help=f"qwen_edit: refuse before any load when torch.cuda.mem_get_info() reports "
                         f"less than this many GiB FREE (default: {DEFAULT_MIN_FREE_VRAM_GIB:g}). "
                         f"Free, not total -- the point is a card somebody else is already using.")
    args = ap.parse_args(argv)
    try:
        return run(
            args.config,
            weights_root=args.weights_root,
            output_root=args.output_root,
            approve=args.approve,
            dry_run_only=args.dry_run_only,
            mode=args.mode,
            dataset_root=args.dataset_root,
            gate_on_cpu=args.gate_on_cpu,
            min_free_vram_gib=args.min_free_vram_gib,
        )
    except FileNotFoundError:
        # Issue #30 finding #4: run() already decided this one -- it only re-raises a
        # FileNotFoundError here once its OWN preflight_done flag is True, i.e. this is a crash
        # AFTER approval (e.g. a dataset file vanishing hours into a run), not a config/path
        # problem. Print the traceback (the bug report the beta asks for) under the distinct
        # EXIT_CRASHED code instead of relabelling it REFUSED. (Pre-approval FileNotFoundError
        # never reaches here -- run() already turned it into a clean REFUSED line + EXIT_REFUSED.)
        import traceback

        traceback.print_exc()
        return EXIT_CRASHED


if __name__ == "__main__":
    sys.exit(main())
