"""The arch gate's ``release`` contract, enforced on CPU instead of discovered in a container.

THE FAILURE THIS PREVENTS, which happened on 2026-09-02 and was paid for FOUR times. The
qwen_image render arm called ``run_qwen_edit_arch_gate(..., model=pipe.transformer, release=True)``.
The gate REFUSES that combination — it can release only a model it loaded itself — and it is
right to: a caller-supplied model's CUDA storage is freed when the LAST reference goes, which the
gate cannot see. But the refusal is a ``ValueError`` raised in-container, after the weights are
loaded and after the $1.48 ceiling is booked. All four band renders died on it. Nothing rendered.

The contract is static: it is a property of the call site's keyword arguments, so it can be read
off the AST. This test does that for every ``run_qwen_edit_arch_gate(`` and
``run_h3_arch_gate(`` call in ``modal/fns.py`` — the two gates share the rule verbatim.

Zero GPU / zero Modal / zero spend.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FNS = REPO / "src" / "signet_trainer" / "modal" / "fns.py"
GATES = {"run_qwen_edit_arch_gate", "run_h3_arch_gate"}


def _gate_calls() -> list[tuple[int, dict[str, ast.expr]]]:
    tree = ast.parse(FNS.read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", None)
        if name in GATES:
            out.append((node.lineno, {kw.arg: kw.value for kw in node.keywords if kw.arg}))
    return out


def _is_true(expr: ast.expr | None) -> bool:
    return isinstance(expr, ast.Constant) and expr.value is True


def test_no_gate_call_passes_release_true_with_a_caller_supplied_model() -> None:
    calls = _gate_calls()
    assert calls, "no arch-gate calls found in modal/fns.py — the scan would pass vacuously"
    offenders = [
        f"{FNS.relative_to(REPO).as_posix()}:{line}"
        for line, kw in calls
        if "model" in kw and _is_true(kw.get("release"))
    ]
    assert not offenders, (
        "an arch-gate call passes BOTH model= and release=True. The gate raises ValueError on that "
        "combination in-container, after the weights are loaded and the ceiling is booked — it "
        "cannot release a model it did not load. Drop release= (the default is False) and let the "
        f"caller own its model's lifetime: {offenders}"
    )


def test_the_qwen_image_render_arm_gates_the_transformer_it_renders_with() -> None:
    """The sample arm must pass ``model=`` — proving the pipeline's OWN transformer, not loading a
    second 40 GB copy that the pipeline never uses."""
    src = FNS.read_text(encoding="utf-8")
    start = src.index("def qwen_image_sample(")
    end = src.index("\ndef ", start + 1) if "\ndef " in src[start + 1 :] else len(src)
    calls = [
        (line, kw) for line, kw in _gate_calls()
        if start <= _offset_of_line(src, line) < end
    ]
    assert len(calls) == 1, f"expected exactly one arch-gate call inside qwen_image_sample, found {len(calls)}"
    _, kw = calls[0]
    assert "model" in kw, "qwen_image_sample must gate the pipeline's own transformer (model=pipe.transformer)"
    assert not _is_true(kw.get("release")), "qwen_image_sample must not ask the gate to release a model it did not load"


def _offset_of_line(src: str, lineno: int) -> int:
    return sum(len(l) + 1 for l in src.splitlines()[: lineno - 1])
