"""Wan 2.2 A14B on the musubi engine — the second locked recipe, diffed against ITS oracle.

Everything here is CPU-only, filesystem-read-only and free. Nothing dispatches, nothing downloads,
nothing touches a GPU. Modal-touching imports happen INSIDE test bodies (never at module top) for
the reason ``test_wan_musubi_stage.py`` records: pytest collection must not pull the SDK into
``sys.modules`` and blind the dry-run purity guards.

WHAT IS BEING DEFENDED, in the order the money is at risk:

  1. the RECIPE is a transcription of lora-gym's ``templates/modal/train_wan22_i2v.py`` (copied to
     ``docs/source-methods/lora-gym-wan22/``), so it is diffed against that file's AST — flags,
     module constants, the ``EXPERT_CONFIG`` table and the timestep windows — rather than restated;
  2. the two experts are the METHOD: their windows partition the timestep range at the boundary
     and never overlap, and a run must declare which one it trains;
  3. the CLIP slot that Wan 2.1 requires is one Wan 2.2 has no consumer for — a set ``clip_id``
     is refused at three layers (resolver, schema, stage), each by name;
  4. the declared expert and the DiT filename must agree, because musubi will train a 'high'
     window against the low-noise weights at an ordinary-looking loss;
  5. ``offload.blocks_to_swap`` reaches musubi's own offloader only when positive, so a default
     config renders the oracle's argv exactly.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from signet_trainer.config.load import load_config
from signet_trainer.runners.wan_musubi import (
    WAN22_BOUNDARIES,
    WAN22_COMPONENT_CONFIG_FIELDS,
    WAN22_EXPERTS,
    WAN22_MUSUBI_RECIPE,
    WAN22_TASKS,
    WanComponents,
    wan22_cache_latents_argv,
    wan22_resolve_component_ids,
    wan22_stage_argv,
    wan22_train_network_argv,
    wan_stage_argv,
)

_REPO = Path(__file__).resolve().parents[1]
_ORACLE = _REPO / "docs" / "source-methods" / "lora-gym-wan22" / "train_wan22_i2v.py"
_EXAMPLE_HIGH = _REPO / "configs" / "wan22_bruno_i2v_high.example.yaml"

_COMPONENTS = WanComponents(
    dit="/weights/wan2.2/wan2.2_i2v_high_noise_14B_fp16.safetensors",
    vae="/weights/wan2.2/wan_2.1_vae.safetensors",
    t5="/weights/wan2.2/models_t5_umt5-xxl-enc-bf16.pth",
    clip=None,
)


# ==================================================================================================
# Oracle readers — the lora-gym template, read off its AST
# ==================================================================================================


def _oracle_tree() -> ast.Module:
    assert _ORACLE.exists(), f"oracle missing: {_ORACLE} — every assertion below is vacuous without it"
    return ast.parse(_ORACLE.read_text(encoding="utf-8"))


def _oracle_module_constants() -> dict[str, str]:
    """``NAME = "literal"`` at module level (OPTIMIZER, LR_SCHEDULER, DISCRETE_FLOW_SHIFT, ...)."""
    out: dict[str, str] = {}
    for node in _oracle_tree().body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)
        ):
            out[node.targets[0].id] = str(node.value.value)
    return out


def _oracle_expert_config() -> dict[str, dict[str, str]]:
    """The ``EXPERT_CONFIG`` dict literal, evaluated."""
    for node in _oracle_tree().body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "EXPERT_CONFIG"
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("EXPERT_CONFIG not found in the oracle")


def _oracle_windows() -> tuple[tuple[str, str], tuple[str, str]]:
    """``min_ts, max_ts = ("900", "1000") if is_high else ("0", "900")`` -> (high, low)."""
    for node in ast.walk(_oracle_tree()):
        if (
            isinstance(node, ast.IfExp)
            and isinstance(node.body, ast.Tuple)
            and isinstance(node.orelse, ast.Tuple)
            and len(node.body.elts) == 2
            and all(isinstance(e, ast.Constant) for e in node.body.elts + node.orelse.elts)
        ):
            high = tuple(str(e.value) for e in node.body.elts)
            low = tuple(str(e.value) for e in node.orelse.elts)
            return high, low  # type: ignore[return-value]
    raise AssertionError("the expert-window conditional was not found in the oracle")


def _oracle_train_flags() -> dict[str, str]:
    """Every ``--flag`` in the oracle's training argv, with its value resolved as far as the AST
    allows: a literal -> the literal; a module constant -> its value; ``expert["key"]`` ->
    ``<expert:key>``; anything else (paths, names, f-strings) -> ``<dynamic>``. Valueless flags
    map to ``""``.
    """
    constants = _oracle_module_constants()
    for node in ast.walk(_oracle_tree()):
        if not isinstance(node, ast.List):
            continue
        literals = [e.value for e in node.elts if isinstance(e, ast.Constant)]
        if "--preserve_distribution_shape" not in literals:
            continue
        flags: dict[str, str] = {}
        elts = node.elts
        for i, elt in enumerate(elts):
            if not (isinstance(elt, ast.Constant) and str(elt.value).startswith("--")):
                continue
            flag = str(elt.value)
            nxt = elts[i + 1] if i + 1 < len(elts) else None
            if nxt is None or (isinstance(nxt, ast.Constant) and str(nxt.value).startswith("--")):
                flags[flag] = ""
            elif isinstance(nxt, ast.Constant):
                flags[flag] = str(nxt.value)
            elif isinstance(nxt, ast.Name):
                flags[flag] = constants.get(nxt.id, "<dynamic>")
            elif (
                isinstance(nxt, ast.Subscript)
                and isinstance(nxt.value, ast.Name)
                and nxt.value.id == "expert"
                and isinstance(nxt.slice, ast.Constant)
            ):
                flags[flag] = f"<expert:{nxt.slice.value}>"
            else:
                flags[flag] = "<dynamic>"
        return flags
    raise AssertionError("no argv list carrying --preserve_distribution_shape in the oracle")


def _rendered_flags(argv: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for i, token in enumerate(argv):
        if token.startswith("--"):
            nxt = argv[i + 1] if i + 1 < len(argv) else "--"
            out[token] = "" if nxt.startswith("--") else nxt
    return out


#: lora-gym's EXPERT_CONFIG keys -> Wan22ExpertRecipe attributes.
_EXPERT_KEYS = {
    "learning_rate": "learning_rate",
    "network_dim": "network_dim",
    "network_alpha": "network_alpha",
    "max_epochs": "max_train_epochs",
    "save_every": "save_every_n_epochs",
}


# ==================================================================================================
# (1) The recipe IS the transcription
# ==================================================================================================


@pytest.mark.parametrize("expert", WAN22_EXPERTS)
def test_the_wan22_training_argv_reproduces_every_lora_gym_flag(expert: str) -> None:
    """Each ``--flag value`` in lora-gym's training call appears in the rendered argv, with the
    value matched wherever the oracle's AST makes it knowable: literals and module constants
    exactly, ``expert[...]`` lookups through ``EXPERT_CONFIG``, the timestep window through the
    ``is_high`` conditional. Paths and names (what signet legitimately re-points) by presence.
    """
    argv = wan22_train_network_argv(
        dataset_config="/ckpt/run/dataset-config.toml",
        components=_COMPONENTS,
        task_mode="i2v",
        expert=expert,
        output_dir="/ckpt/run",
        output_name="run",
        seed=42,
    )
    rendered = _rendered_flags(argv)
    oracle = _oracle_train_flags()
    table = _oracle_expert_config()[expert]
    high_window, low_window = _oracle_windows()
    window = high_window if expert == "high" else low_window

    missing = sorted(set(oracle) - set(rendered))
    assert not missing, f"the rendered argv drops oracle flag(s) {missing}"
    extra = sorted(set(rendered) - set(oracle))
    assert not extra, f"the rendered argv carries flag(s) the oracle does not: {extra}"

    #: The oracle bakes its dataset TOML into the IMAGE at a fixed path (lora-gym mounts it as
    #: /dataset-config.toml); signet renders it at dispatch beside the adapter. Presence only.
    repointed = {"--dataset_config"}
    drifted: dict[str, tuple[str, str]] = {}
    for flag, value in oracle.items():
        if value == "<dynamic>" or flag in repointed:
            continue
        if value.startswith("<expert:"):
            value = table[value[len("<expert:") : -1]]
        if rendered[flag] != value:
            drifted[flag] = (value, rendered[flag])
    assert not drifted, f"value drift vs the oracle (oracle, rendered): {drifted}"
    assert (rendered["--min_timestep"], rendered["--max_timestep"]) == window, (
        f"{expert} window: oracle {window}, rendered "
        f"{(rendered['--min_timestep'], rendered['--max_timestep'])}"
    )
    # The oracle fixes i2v; the seed literal is "42" there and cfg.seed here.
    assert rendered["--task"] == "i2v-A14B" and rendered["--seed"] == "42"
    # The oracle's ``accelerate launch`` prefix, position for position.
    assert argv[:6] == [
        "accelerate", "launch", "--num_cpu_threads_per_process", "1", "--mixed_precision", "fp16"
    ]


def test_the_expert_table_is_the_oracle_expert_config() -> None:
    """``WAN22_MUSUBI_RECIPE.high/.low`` equal lora-gym's ``EXPERT_CONFIG`` field for field."""
    table = _oracle_expert_config()
    assert set(table) == set(WAN22_EXPERTS)
    for expert in WAN22_EXPERTS:
        recipe = WAN22_MUSUBI_RECIPE.expert(expert)
        for oracle_key, attr in _EXPERT_KEYS.items():
            assert getattr(recipe, attr) == table[expert][oracle_key], (
                f"{expert}.{attr}: recipe {getattr(recipe, attr)!r} vs oracle {table[expert][oracle_key]!r}"
            )


def test_the_shared_hyperparameters_are_the_oracle_module_constants() -> None:
    constants = _oracle_module_constants()
    assert WAN22_MUSUBI_RECIPE.discrete_flow_shift == constants["DISCRETE_FLOW_SHIFT"]
    assert WAN22_MUSUBI_RECIPE.optimizer_type == constants["OPTIMIZER"]
    assert WAN22_MUSUBI_RECIPE.lr_scheduler == constants["LR_SCHEDULER"]
    assert WAN22_MUSUBI_RECIPE.lr_scheduler_power == constants["LR_SCHEDULER_POWER"]
    assert WAN22_MUSUBI_RECIPE.lr_scheduler_min_lr_ratio == constants["MIN_LR_RATIO"]


# ==================================================================================================
# (2) The two experts partition the timestep range
# ==================================================================================================


def test_windows_are_the_boundary_and_never_overlap() -> None:
    high_window, low_window = _oracle_windows()
    assert WAN22_MUSUBI_RECIPE.window("i2v", "high") == tuple(int(v) for v in high_window)
    assert WAN22_MUSUBI_RECIPE.window("i2v", "low") == tuple(int(v) for v in low_window)
    for mode, boundary in WAN22_BOUNDARIES.items():
        high = WAN22_MUSUBI_RECIPE.window(mode, "high")
        low = WAN22_MUSUBI_RECIPE.window(mode, "low")
        assert high == (boundary, 1000) and low == (0, boundary)
        assert high[0] == low[1], "the windows must meet at the boundary, not overlap or gap"
    assert set(WAN22_TASKS) == set(WAN22_BOUNDARIES) == {"t2v", "i2v"}
    assert WAN22_TASKS == {"t2v": "t2v-A14B", "i2v": "i2v-A14B"}


def test_unknown_modes_and_experts_are_refused_not_guessed() -> None:
    with pytest.raises(ValueError, match="unknown task mode"):
        WAN22_MUSUBI_RECIPE.task("ti2v")
    with pytest.raises(ValueError, match="unknown expert"):
        WAN22_MUSUBI_RECIPE.window("i2v", "medium")
    with pytest.raises(ValueError, match="unknown expert"):
        WAN22_MUSUBI_RECIPE.expert("both")


# ==================================================================================================
# (3) No CLIP under 2.2; --i2v only for i2v; blocks_to_swap only when positive
# ==================================================================================================


def test_cache_latents_carries_i2v_only_for_i2v_and_never_clip() -> None:
    i2v = wan22_cache_latents_argv(dataset_config="/d.toml", vae="/vae", i2v=True)
    t2v = wan22_cache_latents_argv(dataset_config="/d.toml", vae="/vae", i2v=False)
    assert i2v[-1] == "--i2v" and "--i2v" not in t2v
    assert "--clip" not in i2v and "--clip" not in t2v
    assert i2v[:-1] == t2v


def test_blocks_to_swap_reaches_musubi_only_when_positive() -> None:
    common = dict(
        dataset_config="/d.toml", components=_COMPONENTS, task_mode="i2v", expert="low",
        output_dir="/o", output_name="o", seed=1,
    )
    off = wan22_train_network_argv(**common)
    assert "--blocks_to_swap" not in off, "0 must render the oracle's argv exactly"
    assert "--blocks_to_swap" not in wan22_train_network_argv(**common, blocks_to_swap=0)
    on = wan22_train_network_argv(**common, blocks_to_swap=20)
    assert on[-2:] == ["--blocks_to_swap", "20"] and on[:-2] == off, (
        "the addition is APPENDED after the transcription so the oracle's span stays contiguous"
    )


def test_no_warm_start_is_ever_globbed_into_the_argv() -> None:
    """The oracle's resume path is DELIBERATELY not transcribed.

    lora-gym warm-starts from the newest ``*.safetensors`` in ``/outputs/resume_checkpoints/``
    unconditionally. On 2026-09-04 that file was a rank-42 adapter from another concept: the
    rank-8 HIGH run died on a state_dict size mismatch, and the rank-42 LOW run loaded it
    SILENTLY and trained a contaminated adapter until it was stopped. A warm start is a declared
    input; signet's argv never carries ``--network_weights`` from anywhere but a config field —
    and today no such field exists on this path, so the flag must not appear at all.
    """
    for expert in WAN22_EXPERTS:
        argv = wan22_train_network_argv(
            dataset_config="/d.toml", components=_COMPONENTS, task_mode="i2v", expert=expert,
            output_dir="/o", output_name="o", seed=1, blocks_to_swap=8,
        )
        assert "--network_weights" not in argv and "--resume" not in argv


def test_the_two_generations_share_one_stage_order() -> None:
    """Same labels, same count, same order — so ``wan_train`` iterates either through one loop."""
    v21 = wan_stage_argv(
        dataset_config="/d.toml",
        components=WanComponents(dit="/dit", vae="/vae", t5="/t5", clip="/clip"),
        output_dir="/o", output_name="o", seed=1,
    )
    v22 = wan22_stage_argv(
        dataset_config="/d.toml", components=_COMPONENTS, task_mode="i2v", expert="high",
        output_dir="/o", output_name="o", seed=1,
    )
    assert [label for label, _ in v21] == [label for label, _ in v22] == [
        "cache_latents", "cache_text_encoder_outputs", "train_network"
    ]
    assert all("--clip" not in argv for _, argv in v22)
    assert v22[0][1][-1] == "--i2v"


# ==================================================================================================
# (4) The resolver: three ids, clip refused by name, inherited defaults refused
# ==================================================================================================


def _stub_model(**overrides):
    fields = {
        "model_id": "wan2.2/wan2.2_i2v_high_noise_14B_fp16.safetensors",
        "vae_id": "wan2.2/wan_2.1_vae.safetensors",
        "text_encoder_id": "wan2.2/models_t5_umt5-xxl-enc-bf16.pth",
        "clip_id": None,
    }
    fields.update(overrides)
    return SimpleNamespace(family="wan", wan_generation="2.2", **fields)


def test_a_declared_wan22_block_resolves_three_components_and_clip_is_none() -> None:
    components = wan22_resolve_component_ids(_stub_model())
    assert components.clip is None
    assert set(WAN22_COMPONENT_CONFIG_FIELDS) == {"dit", "vae", "t5"}
    assert components.dit.endswith("high_noise_14B_fp16.safetensors")


def test_a_set_clip_id_is_refused_by_name_under_wan22() -> None:
    with pytest.raises(NotImplementedError, match="no open-CLIP branch"):
        wan22_resolve_component_ids(_stub_model(clip_id="wan2.1/open-clip.pth"))


def test_an_inherited_ltx_default_is_refused_under_wan22_too() -> None:
    from signet_trainer.config.schema import ModelConfig

    gemma = ModelConfig.model_fields["text_encoder_id"].default
    assert gemma
    with pytest.raises(NotImplementedError, match="INHERITED FROM THE LTX DEFAULT"):
        wan22_resolve_component_ids(
            _stub_model(text_encoder_id=gemma), schema_defaults={"text_encoder_id": gemma}
        )


# ==================================================================================================
# (5) The schema: a real config loads; every 2.2 rule refuses by name
# ==================================================================================================


def _low_sibling_text() -> str:
    text = _EXAMPLE_HIGH.read_text(encoding="utf-8")
    return (
        text.replace("wan_expert: high", "wan_expert: low")
        .replace("high_noise_14B", "low_noise_14B")
        .replace("outputs/bruno_wan22_i2v_high", "outputs/bruno_wan22_i2v_low")
    )


def _load_variant(tmp_path: Path, text: str):
    path = tmp_path / "wan22.yaml"
    path.write_text(text, encoding="utf-8")
    return load_config(path)


def test_the_example_pair_loads_and_the_low_sibling_is_three_substitutions_away(tmp_path) -> None:
    high = load_config(_EXAMPLE_HIGH)
    assert high.model.wan_generation == "2.2" and high.model.wan_task == "i2v"
    assert high.model.wan_expert == "high" and high.model.clip_id is None
    low = _load_variant(tmp_path, _low_sibling_text())
    assert low.model.wan_expert == "low" and "low_noise" in low.model.model_id
    assert low.output_dir != high.output_dir, "the pair must not overwrite each other's adapters"


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (("  wan_expert: high\n", ""), "wan_expert is unset"),
        (("  text_encoder_id:", "  clip_id: wan2.1/open-clip.pth\n  text_encoder_id:"), "no open-CLIP branch"),
        (("  wan_engine: musubi\n", "  wan_engine: native\n"), "wan_engine 'native'"),
    ],
)
def test_every_wan22_rule_refuses_at_config_load(tmp_path, edit, match) -> None:
    text = _EXAMPLE_HIGH.read_text(encoding="utf-8")
    assert edit[0] in text, f"test premise gone: {edit[0]!r} not in the example"
    with pytest.raises(ValueError, match=match):
        _load_variant(tmp_path, text.replace(edit[0], edit[1]))


def test_wan21_refuses_an_expert_and_an_i2v_task(tmp_path) -> None:
    """The 2.1 recipe has one DiT and one task; the 2.2 fields must not be silently ignored there."""
    base = (_REPO / "configs" / "wan21_kaboom.example.yaml").read_text(encoding="utf-8")
    assert "  family: wan" in base
    with pytest.raises(ValueError, match="under wan_generation '2.1'"):
        _load_variant(tmp_path, base.replace("  family: wan", "  family: wan\n  wan_expert: high"))
    with pytest.raises(ValueError, match="has no i2v arm"):
        _load_variant(tmp_path, base.replace("  family: wan", "  family: wan\n  wan_task: i2v"))


def test_wan22_fields_under_another_family_are_refused(tmp_path) -> None:
    """Lean field-split: a declared wan_expert under family ltx would be silently ignored."""
    candidates = sorted((_REPO / "configs").glob("*.yaml"))
    base = None
    for path in candidates:
        text = path.read_text(encoding="utf-8")
        if "family: wan" in text or "family:" not in text:
            continue
        try:
            load_config(path)
        except Exception:  # noqa: BLE001 — a config that does not load is not a usable base
            continue
        base = text
        break
    if base is None:
        pytest.skip("no loadable non-wan example config to build the case on")
    with pytest.raises(ValueError, match="read only on family 'wan'"):
        _load_variant(tmp_path, base.replace("model:\n", "model:\n  wan_expert: high\n", 1))


# ==================================================================================================
# (6) The entrypoint: gap check, threaded params, cost line
# ==================================================================================================


def test_a_declared_wan22_config_has_no_gaps_and_a_swapped_expert_is_one() -> None:
    from signet_trainer.modal.entrypoint import _wan_config_gaps

    cfg = load_config(_EXAMPLE_HIGH)
    assert _wan_config_gaps(cfg, mode="train") == []

    swapped = cfg.model_copy(deep=True)
    swapped.model.model_id = "wan2.2/wan2.2_i2v_low_noise_14B_fp16.safetensors"
    gaps = _wan_config_gaps(swapped, mode="train")
    assert len(gaps) == 1 and "names the low-noise expert" in gaps[0], gaps

    unnamed = cfg.model_copy(deep=True)
    unnamed.model.model_id = "wan2.2/expert.safetensors"
    gaps = _wan_config_gaps(unnamed, mode="train")
    assert len(gaps) == 1 and "does not say 'high_noise'" in gaps[0], gaps


def test_the_entrypoint_threads_generation_task_expert_and_blocks_to_swap() -> None:
    from signet_trainer.modal.entrypoint import _wan_train_params

    params = _wan_train_params(load_config(_EXAMPLE_HIGH))
    assert params is not None
    assert params["generation"] == "2.2" and params["task"] == "i2v"
    assert params["expert"] == "high" and params["blocks_to_swap"] == 0
    assert params["clip_id"] is None
    assert params["dit_id"].endswith("high_noise_14B_fp16.safetensors")


def test_the_cost_line_prices_the_experts_epochs_not_the_wan21_recipes(monkeypatch) -> None:
    from signet_trainer.modal import cost, entrypoint

    seen: dict[str, object] = {}
    real = cost.wan_batch_estimate

    def spy(**kwargs):
        seen.update(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(cost, "wan_batch_estimate", spy)
    entrypoint._wan_batch_note(load_config(_EXAMPLE_HIGH))
    assert seen["max_train_epochs"] == int(WAN22_MUSUBI_RECIPE.high.max_train_epochs) == 50


def test_the_stage_reasserts_the_generation_rules_before_touching_weights() -> None:
    """``wan_train`` cannot re-parse its config in-container, so it re-checks what it was handed.

    Read off the SOURCE FILE's AST (the ``test_wan_musubi_stage`` idiom) rather than through the
    Modal Function object, whose accessor for the wrapped callable is deprecated.
    """
    fns_path = _REPO / "src" / "signet_trainer" / "modal" / "fns.py"
    text = fns_path.read_text(encoding="utf-8")
    fn = next(
        node
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.FunctionDef) and node.name == "wan_train"
    )
    args = {a.arg: a for a in [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]}
    for name in ("generation", "task", "expert", "blocks_to_swap"):
        assert name in args, f"wan_train does not take {name}"
    assert not fn.args.defaults and not [d for d in fn.args.kw_defaults if d is not None]
    body = ast.get_source_segment(text, fn) or ""
    assert "unknown generation" in body
    assert "open-CLIP branch" in body
    assert "wan22_stage_argv(" in body and "wan_stage_argv(" in body
