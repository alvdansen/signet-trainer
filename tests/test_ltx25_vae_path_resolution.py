"""Split-pack VAE paths are Volume-relative and MUST be resolved under WEIGHTS_DIR on both 2.5 arms.

First live LTX-2.5 preprocess (2026-08-29, the first time a real split pack was mounted):
``FileNotFoundError: ltx-2.5/vae/ltx-2.5-video-vae-bf16.safetensors`` on the metered A100,
post-approval — ``ltx25.video_vae_path`` / ``audio_vae_path`` were threaded RAW into upstream's
``preprocess_dataset(video_vae_path=)`` / ``load_model(video_vae_path=)`` while ``model_id`` /
``text_encoder_id`` were resolved. These tests pin the resolver and, at the AST level (fns.py imports
``modal`` at module scope, so every fns.py proof here is a source scan), pin that neither arm passes
a raw ``config.ltx25.*`` / parameter VAE path to an upstream call again.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from signet_trainer.models.ltx25_loader import resolve_weights_relative

FNS = Path(__file__).resolve().parents[1] / "src" / "signet_trainer" / "modal" / "fns.py"


# ── the pure resolver ───────────────────────────────────────────────────────────────────────────


def test_none_stays_none_for_the_monolith_layout() -> None:
    assert resolve_weights_relative(None, Path("/weights")) is None


def test_volume_relative_filename_lands_under_weights_dir_as_posix() -> None:
    out = resolve_weights_relative("ltx-2.5/vae/ltx-2.5-video-vae-bf16.safetensors", Path("/weights"))
    assert out == "/weights/ltx-2.5/vae/ltx-2.5-video-vae-bf16.safetensors"
    assert "\\" not in out  # a Windows dry-run host must not produce backslashes for a Linux container


def test_absolute_path_is_never_double_prefixed() -> None:
    assert resolve_weights_relative("/weights/x.safetensors", Path("/weights")) == "/weights/x.safetensors"


# ── AST pins on both arms ───────────────────────────────────────────────────────────────────────


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in fns.py")


def _calls_named(fn: ast.FunctionDef, callee: str) -> list[ast.Call]:
    out: list[ast.Call] = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            f = node.func
            nm = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)
            if nm == callee:
                out.append(node)
    return out


def _kw(call: ast.Call, name: str) -> ast.expr | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _is_raw_ltx25_attr(node: ast.expr | None) -> bool:
    """``config.ltx25.video_vae_path`` / ``.audio_vae_path`` used directly."""
    return (
        isinstance(node, ast.Attribute)
        and node.attr in {"video_vae_path", "audio_vae_path"}
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "ltx25"
    )


def _resolver_assignments(fn: ast.FunctionDef) -> set[str]:
    """Names bound as ``<name> = _resolve_under_weights(...)`` inside the arm."""
    names: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            f = node.value.func
            if isinstance(f, ast.Name) and f.id == "_resolve_under_weights":
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        names.add(t.id)
    return names


@pytest.fixture(scope="module")
def tree() -> ast.Module:
    return ast.parse(FNS.read_text(encoding="utf-8"))


def test_preprocess_arm_rebinds_both_vae_params_through_the_resolver_before_any_upstream_call(
    tree: ast.Module,
) -> None:
    fn = _function(tree, "ltx25_preprocess")
    assert {"video_vae_path", "audio_vae_path"} <= _resolver_assignments(fn)
    # Order (AST line numbers, so docstring prose can never satisfy this): the rebinding must
    # precede the VAE self-check, the canonical pass and the slot encoder.
    bind_lines = [
        node.lineno
        for node in ast.walk(fn)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "_resolve_under_weights"
    ]
    assert bind_lines, "no _resolve_under_weights(...) assignment in ltx25_preprocess"
    last_bind = max(bind_lines)
    for callee in ("assert_ltx25_vae_compression", "preprocess_dataset", "encode_reference_slots"):
        calls = _calls_named(fn, callee)
        assert calls, f"{callee} is no longer called in ltx25_preprocess"
        assert all(last_bind < c.lineno for c in calls), f"{callee} is called before the VAE-path rebinding"


def test_train_arm_passes_resolved_vae_paths_not_raw_config_attrs(tree: ast.Module) -> None:
    fn = _function(tree, "ltx25_train")
    resolved = _resolver_assignments(fn)
    assert {"video_vae_path", "audio_vae_path"} <= resolved
    loads = _calls_named(fn, "load_ltx25_components")
    assert loads, "ltx25_train no longer calls load_ltx25_components"
    for call in loads:
        for name in ("video_vae_path", "audio_vae_path"):
            val = _kw(call, name)
            assert val is not None, f"load_ltx25_components call lacks {name}="
            assert not _is_raw_ltx25_attr(val), f"{name}= is the RAW config attribute"
            assert isinstance(val, ast.Name) and val.id in resolved
    checks = _calls_named(fn, "assert_ltx25_vae_compression")
    assert checks and all(
        not _is_raw_ltx25_attr(c.args[1] if len(c.args) > 1 else _kw(c, "video_vae_path")) for c in checks
    )


def test_no_raw_ltx25_vae_attr_reaches_an_upstream_call_anywhere_in_the_two_arms(tree: ast.Module) -> None:
    for arm in ("ltx25_preprocess", "ltx25_train"):
        fn = _function(tree, arm)
        for call in ast.walk(fn):
            if not isinstance(call, ast.Call):
                continue
            f = call.func
            nm = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")
            if nm in {"preprocess_dataset", "load_ltx25_components", "assert_ltx25_vae_compression", "encode_reference_slots"}:
                for kw in call.keywords:
                    assert not _is_raw_ltx25_attr(kw.value), f"{arm}: {nm}({kw.arg}=) gets a raw ltx25 attr"
                for a in call.args:
                    assert not _is_raw_ltx25_attr(a), f"{arm}: {nm} positional arg is a raw ltx25 attr"
