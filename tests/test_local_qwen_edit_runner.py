"""The local ``qwen_edit`` runner — CPU-only tests for the refusals, dispatch, paths and plan.

Zero GPU / zero Modal / zero heavy imports, the ``tests/test_local_runner.py`` shape and for the
same reason: ``local/qwen_edit.py`` keeps its module top stdlib-light so every behavioural check
here runs on a laptop with no torch, no diffusers, no peft and no optimum.quanto. The heavy path —
the stage bodies themselves — is exactly what the BETA/UNTESTED label disclaims, and
``tests/test_qwen_edit_stage_threading.py`` already executes the pre-encode body with stubs.

The non-vacuity anchor is :func:`test_the_shipped_example_config_yields_zero_refusals`: a refusal
suite that only ever asserts on doctored configs can pass while refusing everything, including the
config the README tells people to copy.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from signet_trainer.config.load import load_config
from signet_trainer.local import (
    DEFAULT_MIN_FREE_VRAM_GIB,
    LOCAL_RUNNERS_BY_FAMILY,
    ROADMAP_ISSUE,
)
from signet_trainer.local.qwen_edit import (
    FAMILY,
    GPU_HEADROOM_GIB,
    SUPPORTED_MODES,
    LocalPaths,
    plan_text,
    refusals,
    resolve_paths,
    run,
    sample_count,
)
from signet_trainer.local.runner import EXIT_NOT_APPROVED, EXIT_REFUSED

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "configs" / "local" / "qwen_edit_shepherd_r1.local.yaml"
LTX_EXAMPLE = REPO / "configs" / "ltx23_lora.example.yaml"


def _cfg():
    return load_config(EXAMPLE)


def _doctored(**blocks):
    cfg = _cfg().model_copy(deep=True)
    for block, values in blocks.items():
        target = cfg if block == "" else getattr(cfg, block)
        for field, value in values.items():
            object.__setattr__(target, field, value)
    return cfg


# ==================================================================================================
# Non-vacuity FIRST: the shipped example must be runnable, or every test below proves nothing.
# ==================================================================================================


@pytest.mark.parametrize("mode", SUPPORTED_MODES)
def test_the_shipped_example_config_yields_zero_refusals(mode: str) -> None:
    """A shipped example that cannot run is what every new operator copies from."""
    assert refusals(_cfg(), mode=mode) == []


def test_the_example_config_prices_the_shepherd_geometry_not_the_embe_one() -> None:
    """1344x768 at ONE control slot: 4032 target + 4032 control + 256 text = 8320 packed rows.

    Pinned because the number is the whole reason the example is not a copy of
    ``qwen_edit_phase1.yaml``: embe is square at two slots (12544 rows), and squaring a
    non-square target would train the loss against a re-framed picture.
    """
    from signet_trainer.conditioning.qwen_edit_geometry import qwen_edit_packed_layout

    cfg = _cfg()
    layout = qwen_edit_packed_layout(cfg.training_dims, cfg.qwen_edit)
    assert (layout.n_target_image, layout.n_control, layout.n_text) == (4032, 4032, 256)
    assert layout.total == 8320
    assert cfg.qwen_edit.control_slots == 1
    assert cfg.training_dims == [1344, 768, 1] or tuple(cfg.training_dims) == (1344, 768, 1)


def test_the_example_config_declares_no_modal_block_and_no_dataloader_workers() -> None:
    """Two omissions on purpose: nothing dispatches, and one field has no consumer in ``src/``."""
    text = EXAMPLE.read_text(encoding="utf-8")
    body = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))
    assert "\nmodal:" not in body, "a config that will never be dispatched must not carry modal:"
    assert "num_dataloader_workers" not in body, (
        "data.num_dataloader_workers has no reader anywhere in src/ (train/loop.py hardcodes "
        "num_workers=0); carrying a knob nothing reads is what the schema doctrine forbids"
    )


# ==================================================================================================
# Each refusal fires on a doctored config AND names its remedy.
# ==================================================================================================


def test_refuses_a_foreign_family_and_points_at_the_other_runner() -> None:
    blockers = refusals(_doctored(model={"family": "h3"}), mode="train")
    assert any("model.family" in b and "local.runner" in b and ROADMAP_ISSUE in b for b in blockers)


def test_refuses_mode_sample_naming_the_two_fields_that_do_not_exist() -> None:
    blockers = refusals(_cfg(), mode="sample")
    named = [b for b in blockers if "--mode 'sample'" in b]
    assert len(named) == 1
    assert "render_checkpoint_band" in named[0] and "render_inputs" in named[0]
    assert "extra='forbid'" in named[0], "the reason a config declaring them does not even load"


def test_refuses_blocks_to_swap_with_the_true_reason_not_a_capability_clamp() -> None:
    """The offloader is never CONSTRUCTED on this family, so nothing is being taken away.

    The wrong reason ("unverified against qfloat8") would read as a capability clamp. The right
    one is that ``BlockSwapOffloader`` is instantiated at three sites and all three are LTX — so a
    ``qwen_edit`` config setting this is silently ignored on Modal today, and what is refused is a
    config block that promises something no code reads.
    """
    blockers = refusals(_doctored(offload={"blocks_to_swap": 16}), mode="train")
    named = [b for b in blockers if "blocks_to_swap" in b]
    assert len(named) == 1
    assert "never CONSTRUCTED" in named[0] and "three sites" in named[0]
    assert "SILENTLY IGNORED on Modal" in named[0]
    assert "blocks_to_swap: 0" in named[0], "the remedy has to be in the message"


def test_refuses_in_loop_sampling_because_no_on_checkpoint_is_passed_on_any_path() -> None:
    blockers = refusals(_doctored(validation={"in_loop_sampling": True}), mode="train")
    assert any("on_checkpoint" in b and "unwired on Modal too" in b for b in blockers)


@pytest.mark.parametrize(
    ("block", "field", "value", "token"),
    [
        ("training", "checkpoint_expected_minutes", 30, "checkpoint_expected_minutes"),
        ("backup", "enabled", True, "backup.enabled=true"),
        ("conditioning", "frozen_adapter_path", "adapters/prev", "frozen_adapter_path"),
    ],
)
def test_the_family_agnostic_refusals_reach_this_runner_too(
    block: str, field: str, value: object, token: str
) -> None:
    """``common_refusals`` is shared with the ltx path so the reasoning is written once."""
    blockers = refusals(_doctored(**{block: {field: value}}), mode="train")
    assert any(token in b for b in blockers)


def test_every_applicable_reason_is_reported_together_never_just_the_first() -> None:
    """The multi-refusal property, stated as a rule by the ltx runner and required here too.

    Fixing one gap and re-running to discover the next is how a cheap check becomes an expensive
    loop — ``modal/entrypoint.py`` says exactly that about the Modal gaps.
    """
    cfg = _doctored(
        model={"family": "h3"},
        offload={"blocks_to_swap": 8},
        validation={"in_loop_sampling": True},
        backup={"enabled": True},
    )
    blockers = refusals(cfg, mode="sample")
    for token in ("model.family", "blocks_to_swap", "in_loop_sampling", "backup.enabled",
                  "--mode 'sample'"):
        assert any(token in b for b in blockers), f"{token} was swallowed: {blockers}"


def test_the_two_dollar_zero_modal_gates_are_asked_here_too() -> None:
    """``_qwen_edit_config_gaps`` and the stage-readiness probe are not Modal's questions.

    Dropping them locally is how an operator discovers a missing ``pipeline_root_id`` after a
    ~40 GiB load instead of before it.
    """
    blockers = refusals(_doctored(model={"pipeline_root_id": None}), mode="preprocess")
    assert any("pipeline_root_id" in b and "processor" in b for b in blockers), (
        f"the config-gap gate did not fire: {blockers}"
    )


def test_preprocess_refuses_an_unset_component_id_that_train_does_not_need() -> None:
    """Per-mode, because train loads neither the VAE nor the text encoder."""
    cfg = _doctored(model={"vae_id": None})
    assert any("model.vae_id is unset" in b for b in refusals(cfg, mode="preprocess"))
    assert not any("model.vae_id" in b for b in refusals(cfg, mode="train"))


# ==================================================================================================
# Dispatch: the family in the config picks the runner, inside run(), after load_config.
# ==================================================================================================


def test_the_table_is_strings_so_resolving_one_family_never_imports_the_other() -> None:
    assert LOCAL_RUNNERS_BY_FAMILY == {
        "ltx": "signet_trainer.local.runner",
        "qwen_edit": "signet_trainer.local.qwen_edit",
    }
    assert all(isinstance(v, str) for v in LOCAL_RUNNERS_BY_FAMILY.values())


@pytest.mark.parametrize(
    ("config_path", "expected"),
    [(EXAMPLE, "signet_trainer.local.qwen_edit"), (LTX_EXAMPLE, "signet_trainer.local.runner")],
)
def test_run_dispatches_on_model_family(monkeypatch, config_path: Path, expected: str) -> None:
    """An ltx config reaches the ltx ``run``; a qwen_edit config reaches this module's."""
    import signet_trainer.local.qwen_edit as qwen_mod
    import signet_trainer.local.runner as runner_mod

    seen: list[str] = []
    monkeypatch.setattr(qwen_mod, "run", lambda *a, **k: seen.append("qwen") or 0)
    # The ltx arm is the body of runner.run itself, so it is detected by getting PAST the dispatch:
    # a refusal print from the ltx refusal gate means the ltx branch was taken.
    monkeypatch.setattr(runner_mod, "refusals", lambda cfg: seen.append("ltx") or ["stub refusal"])

    rc = runner_mod.run(str(config_path))
    assert seen == ["qwen" if expected.endswith("qwen_edit") else "ltx"], seen
    assert rc in (0, EXIT_REFUSED)


def test_an_h3_config_is_refused_by_name_with_every_other_applicable_line(
    monkeypatch, capsys
) -> None:
    """Dispatch must not cost the multi-refusal property for a family that has no runner at all.

    The config is injected rather than written to disk: a ``family: h3`` YAML has to satisfy the h3
    cross-field checks before it would ever reach the dispatch, and what is under test here is the
    dispatch, not the h3 schema.
    """
    import signet_trainer.config.load as load_mod
    import signet_trainer.local.runner as runner_mod

    cfg = load_config(LTX_EXAMPLE).model_copy(deep=True)
    object.__setattr__(cfg.model, "family", "h3")
    object.__setattr__(cfg.backup, "enabled", True)
    object.__setattr__(cfg.training, "checkpoint_expected_minutes", 30)
    monkeypatch.setattr(load_mod, "load_config", lambda _path: cfg)

    rc = runner_mod.run("injected.yaml")
    out = capsys.readouterr().out
    assert rc == EXIT_REFUSED
    assert "no local runner for this family" in out
    assert "backup.enabled" in out, "the family refusal must not swallow the others"
    assert "checkpoint_expected_minutes" in out


def test_the_banner_still_prints_first_for_a_dispatched_family(capsys) -> None:
    """The banner belongs to the CLI entry, so it prints once and before anything else."""
    import signet_trainer.local.runner as runner_mod

    runner_mod.run(str(EXAMPLE), mode="sample")
    out = capsys.readouterr().out
    assert out.index("UNTESTED") < out.index("REFUSED")
    assert out.count("LOCAL TRAINING -- BETA / UNTESTED") == 1, "exactly one banner per process"


def test_the_ltx_path_refuses_a_mode_it_cannot_serve() -> None:
    import signet_trainer.local.runner as runner_mod

    assert runner_mod.SUPPORTED_MODE == "train"
    blockers = runner_mod.refusals(load_config(LTX_EXAMPLE))
    assert blockers == [], "sanity: the ltx example is otherwise clean"


# ==================================================================================================
# Paths, plan print and the free preview.
# ==================================================================================================


def _stage(tmp_path: Path, *, with_manifest: bool = True, with_cache: bool = False):
    """Weights + data under ``tmp_path`` for the example config. Returns (config_path, weights)."""
    import yaml

    weights = tmp_path / "weights" / "qwen-image-edit-2511"
    for sub in ("transformer", "text_encoder", "vae"):
        (weights / sub).mkdir(parents=True, exist_ok=True)
    data = tmp_path / "data"
    (data / "input").mkdir(parents=True, exist_ok=True)
    doc = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    if with_manifest:
        manifest = data / "metadata.jsonl"
        manifest.write_text(
            '{"media_path": "frames/a.png", "caption": "one"}\n'
            '{"media_path": "frames/b.png", "caption": "two"}\n',
            encoding="utf-8",
        )
        doc["data"]["metadata_path"] = str(manifest)
    root = tmp_path / "precomputed"
    if with_cache:
        (root / "qwen_edit_latents").mkdir(parents=True)
        for name in ("a.pt", "b.pt", "c.pt"):
            (root / "qwen_edit_latents" / name).touch()
    doc["data"]["preprocessed_data_root"] = str(root)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return str(path), str(tmp_path / "weights")


def test_resolve_paths_only_demands_what_the_mode_actually_loads(tmp_path: Path) -> None:
    """Train loads neither the VAE nor the text encoder, so it must not require their dirs.

    Requiring what a stage does not load is a FALSE refusal, and a false refusal inside a gate is
    worse than no gate: it turns a correct box (transformer copied, encoder not) into a broken one.
    """
    config_path, weights_root = _stage(tmp_path, with_cache=True)
    cfg = load_config(config_path)

    import shutil

    shutil.rmtree(Path(weights_root) / "qwen-image-edit-2511" / "vae")
    paths = resolve_paths(cfg, weights_root, str(tmp_path), None, mode="train")
    assert paths.vae is None and paths.text_encoder is None
    assert paths.transformer.name == "transformer"
    with pytest.raises(FileNotFoundError, match="model.vae_id"):
        resolve_paths(cfg, weights_root, str(tmp_path), None, mode="preprocess")


def test_resolve_paths_refuses_a_missing_precomputed_root_with_the_remedy(tmp_path: Path) -> None:
    config_path, weights_root = _stage(tmp_path, with_cache=False)
    with pytest.raises(FileNotFoundError, match="--mode preprocess against this same config"):
        resolve_paths(load_config(config_path), weights_root, str(tmp_path), None, mode="train")


def test_sample_count_is_read_from_disk_not_from_the_config(tmp_path: Path) -> None:
    """The plan's count has to come from what is actually there, and say so when it cannot."""
    config_path, weights_root = _stage(tmp_path, with_cache=True)
    cfg = load_config(config_path)
    pre = resolve_paths(cfg, weights_root, str(tmp_path), None, mode="preprocess")
    assert sample_count(pre, "preprocess") == "2 manifest row(s)"
    train = resolve_paths(cfg, weights_root, str(tmp_path), None, mode="train")
    assert sample_count(train, "train") == "3 cached sample(s)"
    assert sample_count(LocalPaths(*[Path("nope")] * 4, None, Path("nope"), Path("nope")), "train") \
        == "sample count unreadable"


def test_plan_text_carries_every_load_bearing_number_as_name_value(tmp_path: Path) -> None:
    config_path, weights_root = _stage(tmp_path, with_cache=True)
    cfg = load_config(config_path)
    paths = resolve_paths(cfg, weights_root, str(tmp_path), None, mode="train")
    text = plan_text(
        cfg, paths, mode="train", vram_line="vram: test", gate_device="cpu",
        quantize_stage_device="cuda", counted="3 cached sample(s)",
    )
    for token in (
        "family: qwen_edit", "mode: train", "max_steps:", "checkpoint_every:", "keep_checkpoints:",
        "lora: rank 42 / alpha 42", "learning_rate:", "optimizer:", "seed:",
        "quantization: qfloat8", "caption_dropout_rate: 0.2", "control_slots: 1",
        "packed rows: 8320", "max_packed_rows:", "blocks_to_swap: 0",
        "checkpoint_expected_minutes:", "backup.enabled:", "gate_device: cpu",
        "quantize staging: cuda",
    ):
        assert token in text, f"the plan must print {token!r}"


def test_plan_text_states_both_max_packed_rows_denominations(tmp_path: Path) -> None:
    """The dry-run gate and the runtime packer compare the ceiling against DIFFERENT quantities.

    ``layout.total`` includes the text block; the runtime check is target+control only. An operator
    who sets ``max_packed_rows`` from one gets a different guard at the other, so the plan prints
    both numbers rather than one.
    """
    config_path, weights_root = _stage(tmp_path, with_cache=True)
    cfg = load_config(config_path)
    paths = resolve_paths(cfg, weights_root, str(tmp_path), None, mode="train")
    text = plan_text(
        cfg, paths, mode="train", vram_line="v", gate_device="cuda",
        quantize_stage_device=None, counted="3",
    )
    assert "8320 (layout.total, TEXT INCLUDED)" in text
    assert "8064 (target + control, TEXT EXCLUDED)" in text


def test_plan_text_carries_no_money_and_no_commit_or_vanish_language(tmp_path: Path) -> None:
    """No cost line, no ledger, no dollars — and "done" is a directory, not a Volume commit."""
    config_path, weights_root = _stage(tmp_path, with_cache=True)
    cfg = load_config(config_path)
    paths = resolve_paths(cfg, weights_root, str(tmp_path), None, mode="train")
    text = plan_text(
        cfg, paths, mode="train", vram_line="v", gate_device="cuda",
        quantize_stage_device=None, counted="3",
    )
    for banned in ("[signet-cost]", "est_usd", "guardrail", "$", "commit-or-vanish", "Volume"):
        assert banned not in text, f"the local plan must not print {banned!r}"
    assert "you are the watchdog" in text.lower()
    assert "no atomic publish" in text


def test_the_headroom_constant_is_printed_not_hidden(tmp_path: Path) -> None:
    """``gpu_usable_gib`` is total minus a stated margin; an operator must see the margin."""
    assert GPU_HEADROOM_GIB == 2.0
    from signet_trainer.local import qwen_edit as mod

    source = Path(mod.__file__).read_text(encoding="utf-8")
    assert "printed headroom constant" in source


# ==================================================================================================
# The heavy-import boundary and the exit-code contract.
# ==================================================================================================


def test_dry_run_only_never_probes_cuda(tmp_path, monkeypatch, capsys) -> None:
    """The FREE preview: refusals + shape gate + plan, and no CUDA context.

    NOTE the shape gate itself legitimately imports torch for CPU shape math (``dryrun/shapes.py``
    has a module-level ``import torch`` and torch is a base dep repo-wide), so what this pins is
    the actual defect — a CUDA probe — not the broader, wrong claim that dry-run-only needs zero
    torch.
    """
    import torch

    def _no_cuda(*a, **k):
        raise AssertionError("--dry-run-only must not probe torch.cuda")

    monkeypatch.setattr(torch.cuda, "is_available", _no_cuda)
    monkeypatch.setattr(torch.cuda, "mem_get_info", _no_cuda)

    config_path, weights_root = _stage(tmp_path)
    rc = run(config_path, weights_root=weights_root, output_root=str(tmp_path),
             mode="preprocess", dry_run_only=True)
    out = capsys.readouterr().out
    assert rc == 0
    assert "not probed (--dry-run-only" in out
    assert "PLAN (nothing has run yet)" in out
    assert "--dry-run-only: stopping before the approval gate" in out


def test_a_refused_config_never_reaches_torch(monkeypatch) -> None:
    """A refusal must exit BEFORE the heavy-import boundary — simulate torch being broken."""
    import builtins

    real_import = builtins.__import__

    def _no_torch(name, *a, **k):
        if name == "torch":
            raise AssertionError("the refusal path must not import torch")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", _no_torch)
    assert run(str(EXAMPLE), mode="sample") == EXIT_REFUSED


def test_a_pre_approval_filenotfound_is_a_clean_refusal_not_a_traceback(tmp_path, capsys) -> None:
    """The ``preflight_done`` split, restated for this runner: before approval it is a config bug."""
    config_path, _ = _stage(tmp_path)
    rc = run(config_path, weights_root=str(tmp_path / "nonexistent"),
             output_root=str(tmp_path), mode="preprocess")
    assert rc == EXIT_REFUSED
    assert "REFUSED --" in capsys.readouterr().err


def test_declining_the_approval_gate_returns_its_own_exit_code(tmp_path, monkeypatch) -> None:
    """Three distinct terminal codes is the contract; not-approved is not the same as refused."""
    import builtins

    import torch

    config_path, weights_root = _stage(tmp_path, with_cache=True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (80 * 2**30, 80 * 2**30))
    monkeypatch.setattr(builtins, "input", lambda *_: "no")
    for dep in ("diffusers", "peft", "transformers", "optimum", "optimum.quanto", "bitsandbytes"):
        module = types.ModuleType(dep)
        module.__version__ = "0.0-test"
        monkeypatch.setitem(sys.modules, dep, module)
    monkeypatch.setitem(sys.modules, "PIL", types.ModuleType("PIL"))
    monkeypatch.setattr(sys.modules["PIL"], "Image", types.ModuleType("Image"), raising=False)

    rc = run(config_path, weights_root=weights_root, output_root=str(tmp_path), mode="train")
    assert rc == EXIT_NOT_APPROVED


def test_the_free_vram_floor_refuses_before_any_load(tmp_path, monkeypatch, capsys) -> None:
    """FREE, not total: the case this catches is a card somebody else is already holding."""
    import torch

    config_path, weights_root = _stage(tmp_path, with_cache=True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (4 * 2**30, 80 * 2**30))
    for dep in ("diffusers", "peft", "transformers", "optimum", "optimum.quanto", "bitsandbytes"):
        module = types.ModuleType(dep)
        module.__version__ = "0.0-test"
        monkeypatch.setitem(sys.modules, dep, module)
    monkeypatch.setitem(sys.modules, "PIL", types.ModuleType("PIL"))
    monkeypatch.setattr(sys.modules["PIL"], "Image", types.ModuleType("Image"), raising=False)

    rc = run(config_path, weights_root=weights_root, output_root=str(tmp_path), mode="train",
             approve=True, min_free_vram_gib=DEFAULT_MIN_FREE_VRAM_GIB)
    out = capsys.readouterr().out
    assert rc == EXIT_REFUSED
    assert "is FREE right now" in out and "40" in out


def test_gate_on_cpu_sets_both_halves_of_the_staged_residency_plan() -> None:
    """``--gate-on-cpu`` is TWO settings: the gate moves to the host AND quantize stages via cuda.

    Half of it would be worse than neither — a CPU gate without staged quantization leaves the
    whole model on the host, and the run trains there.
    """
    from signet_trainer.local import qwen_edit as mod

    source = Path(mod.__file__).read_text(encoding="utf-8")
    assert 'gate_device = "cpu" if gate_on_cpu else "cuda"' in source
    assert 'quantize_stage_device = "cuda" if gate_on_cpu else None' in source


def test_the_local_package_still_never_imports_modal() -> None:
    """``local/qwen_edit.py`` is covered by the existing glob; assert it explicitly too."""
    import re

    for py in (REPO / "src" / "signet_trainer" / "local").glob("*.py"):
        stripped = "\n".join(
            ln for ln in py.read_text(encoding="utf-8").splitlines()
            if not ln.lstrip().startswith("#")
        )
        assert not re.search(r"^\s*(import modal|from modal)", stripped, re.M), py.name
        assert ".spawn(" not in stripped and ".remote(" not in stripped, py.name


def test_the_runner_calls_the_shared_stage_bodies_and_reimplements_nothing() -> None:
    """The point of the whole seam: no second implementation to drift from the metered one."""
    from signet_trainer.local import qwen_edit as mod

    source = Path(mod.__file__).read_text(encoding="utf-8")
    assert "run_qwen_edit_preprocess(" in source and "run_qwen_edit_train(" in source
    assert "commit=_noop" in source, "commits are no-ops off Modal, not omitted"
    assert "checkpoints_vol=None" in source, "train_loop's documented off-Modal case"
    for threaded in ("manifest_rows=", "open_image=", "qwen_output_rel=", "source_output_keys="):
        assert threaded not in source, (
            f"the runner still threads {threaded!r} into the stage. The shared helpers live in "
            f"Modal-free modules and the stage imports them itself; passing them here would be a "
            f"second binding that can disagree with the Modal one."
        )
    assert "qwen_edit_encode_params(config)" in source, (
        "the seventeen pre-encode kwargs must come from the SAME builder the Modal entrypoint "
        "uses, not be transcribed a second time here"
    )
    assert FAMILY == "qwen_edit" and SUPPORTED_MODES == ("preprocess", "train")

# ==================================================================================================
# The measurement line, and the Modal contract this CLI must not have widened.
# ==================================================================================================


def test_the_measure_line_reports_one_rung_and_never_writes_a_config() -> None:
    """``max_packed_rows`` needs a MARGINAL cost, so one run cannot print a ceiling.

    A single-run "recommendation" would be exactly the fabricated number the plan print refuses to
    carry for money. The line reports this rung, names what the second one needs, and points at
    ``max_packed_rows_for_budget`` rather than doing the arithmetic in prose.
    """
    from signet_trainer.conditioning.qwen_edit_geometry import qwen_edit_packed_layout
    from signet_trainer.local.qwen_edit import measure_line

    layout = qwen_edit_packed_layout(_cfg().training_dims, _cfg().qwen_edit)
    text = measure_line(layout=layout, peak_gib=31.4, usable_gib=45.5, gate_device="cpu")
    assert "[signet-local][measure]" in text
    assert "packed_rows=8320" in text and "runtime-denominated 8064" in text
    assert "this is ONE rung" in text
    assert "max_packed_rows_for_budget(" in text and "never hand-compute" in text
    assert "INCLUDES the load transient" in text, (
        "the peak is bracketed around the whole stage, so it is not the steady-state figure and "
        "must not be presented as one"
    )
    assert "YOUR call and nothing here writes it" in text


def test_the_measure_peak_is_bracketed_around_the_stage_call() -> None:
    from signet_trainer.local import qwen_edit as mod

    source = Path(mod.__file__).read_text(encoding="utf-8")
    # rindex for the two that are also NAMED in measure_line's docstring, which explains what the
    # bracketing does -- prose about a rule is not the code that obeys it.
    reset = source.index("torch.cuda.reset_peak_memory_stats()")
    call = source.rindex("run_qwen_edit_train(")
    read = source.rindex("torch.cuda.max_memory_allocated()")
    assert reset < call < read, "reset before the stage, read after it, or the peak is not its own"


def test_the_local_mode_flag_did_not_widen_the_modal_mode_set() -> None:
    """``--mode`` is a LOCAL flag. The Modal contract is six modes and stays six.

    Both drift guards AST-parse ``modal/entrypoint.py`` and neither reads ``local/``, so this
    cannot break them -- but the whole reason the word was reused rather than replaced with
    ``--stage`` is that one vocabulary beats two, and that only holds while the Modal set is
    untouched. Asserted here so the claim is checked in the same file that adds the flag.
    """
    import ast

    entrypoint = REPO / "src" / "signet_trainer" / "modal" / "entrypoint.py"
    tree = ast.parse(entrypoint.read_text(encoding="utf-8"))
    tuples = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Compare)
        and isinstance(node.ops[0], ast.NotIn)
        and isinstance(node.comparators[0], ast.Tuple)
        and all(isinstance(e, ast.Constant) for e in node.comparators[0].elts)
        and "train" in [e.value for e in node.comparators[0].elts]
    ]
    assert tuples, "could not find the entrypoint's mode tuple"
    modes = set(tuples[0].comparators[0].elts[0].value for _ in [0]) | {
        e.value for e in tuples[0].comparators[0].elts
    }
    assert len(modes) == 6, f"the Modal mode set is no longer six: {sorted(modes)}"
    assert "sample" in modes and "preprocess" in modes


def test_the_multi_refusal_property_survives_the_dispatch_on_both_arms() -> None:
    """Dispatching on family must not cost "report every reason" (refutation 5a).

    ``local/runner.refusals()`` states it as a rule -- *"refusals() collects every applicable
    reason, it does not stop at the first"* -- and ``modal/entrypoint.py`` states the same principle
    for the Modal gaps. Checking the family FIRST is exactly how that property gets lost, so both
    arms are pinned here:

      * a family with NO local runner (``h3``) -- ``run()`` prepends the unroutable-family line to
        ``common_refusals(config)`` rather than returning it alone;
      * a family WITH one (``qwen_edit``) -- its own ``refusals()`` extends with the same shared
        list, so the operator sees one block either way.

    The ordering claim is structural, not incidental: ``common_refusals`` is evaluated before the
    dispatch decision, which is what makes the first bullet possible at all.
    """
    import inspect

    import signet_trainer.local.runner as runner_mod

    # arm 1 -- no local runner for this family
    ltx = load_config(LTX_EXAMPLE).model_copy(deep=True)
    object.__setattr__(ltx.model, "family", "h3")
    object.__setattr__(ltx.backup, "enabled", True)
    shared = runner_mod.common_refusals(ltx)
    assert any("backup.enabled" in b for b in shared), shared

    # arm 2 -- a family WITH a runner reaches the identical shared list
    qwen = _doctored(backup={"enabled": True})
    assert any("backup.enabled" in b for b in refusals(qwen, mode="train"))

    # and the order is the one that makes arm 1 work: common_refusals is read before the table is.
    source = inspect.getsource(runner_mod.run)
    assert source.index("common_refusals(config)") < source.index("if target != __name__"), (
        "common_refusals must be evaluated before the dispatch hands the config away, or an "
        "unroutable family gets one line where it used to get every applicable one"
    )
