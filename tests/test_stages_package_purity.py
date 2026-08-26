"""``stages/`` must never reach Modal — that is the whole reason the package exists.

``local/`` imports these stage bodies to run the identical order of operations off Modal. If a
module here grew an ``import modal``, a ``.spawn(`` or a ``.remote(``, a local run would either die
on a missing SDK or — worse — dispatch metered work from a path whose entire contract is that it
spends nothing. The same assertion ``tests/test_local_runner.py::test_local_package_never_imports_
modal`` makes over ``local/*.py``, applied to the package on the other side of the seam.

Comments AND docstrings are stripped before scanning — one step further than the ``local/`` test,
which strips comments only. These modules carry the prose that moved WITH the bodies, and that
prose names the very verbs being banned: the readiness gate's docstring says "called AFTER
``_require_approval`` and BEFORE ``.spawn(``", and ``dataset_vol.commit`` is explained all over
``qwen_edit.py``. Prose that argues for a rule is not a violation of it. Executable text is what is
checked, and :func:`test_the_scanner_still_sees_a_planted_violation` proves the stripping did not
turn the scan into a tautology.

This runs on CPU with nothing installed beyond the standard library: it reads the files.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_PKG = REPO / "src" / "signet_trainer" / "stages"


def _modules() -> list[Path]:
    found = sorted(_PKG.glob("*.py"))
    assert found, f"no modules found under {_PKG} — the glob is broken, not the package"
    return found


def _strip_prose(src: str) -> str:
    """Drop triple-quoted blocks + line comments so prose can never satisfy — or fail — a scan."""
    src = re.sub(r'"""(?:.|\n)*?"""', "", src)
    src = re.sub(r"'''(?:.|\n)*?'''", "", src)
    return "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("#"))


def _stripped(path: Path) -> str:
    return _strip_prose(path.read_text(encoding="utf-8"))


def _violations(stripped: str) -> list[str]:
    found = []
    if re.search(r"^\s*(import modal|from modal)", stripped, re.M):
        found.append("imports the Modal SDK")
    if ".spawn(" in stripped:
        found.append("calls .spawn(")
    if ".remote(" in stripped:
        found.append("calls .remote(")
    return found


@pytest.mark.parametrize("module", _modules(), ids=lambda p: p.name)
def test_no_module_in_stages_imports_modal_or_dispatches(module: Path) -> None:
    """No ``import modal``, no ``.spawn(``, no ``.remote(`` — the ``local/*.py`` rule, here too."""
    assert not _violations(_stripped(module)), (
        f"{module.name} {', '.join(_violations(_stripped(module)))}. A stage BODY takes its mounts "
        f"and its commits as parameters precisely so ``local/`` can run it without the SDK, and "
        f"dispatch lives behind the approval gate in ``modal/entrypoint.py`` — a stage body that "
        f"could spawn is a second, ungated cost line."
    )


def test_the_scanner_still_sees_a_planted_violation() -> None:
    """The stripping is not a tautology: each banned form is still caught in executable text."""
    for planted in ("import modal\n", "from modal import Volume\n", "x = f.spawn(1)\n", "f.remote()\n"):
        source = '"""A docstring that mentions import modal and .spawn( and .remote(."""\n' + planted
        assert _violations(_strip_prose(source)), f"{planted!r} slipped past the scanner"
    assert not _violations(
        _strip_prose('"""Prose naming import modal, .spawn( and .remote(."""\n# import modal\n')
    ), "prose and comments must NOT trip the scanner"


@pytest.mark.parametrize("module", _modules(), ids=lambda p: p.name)
def test_no_module_in_stages_imports_anything_heavy_at_module_scope(module: Path) -> None:
    """Heavy imports stay FUNCTION-LOCAL (Anti-Pattern 6): importing a stage must cost nothing.

    Both ``$0`` gates and the local runner's refusal path import from this package BEFORE they know
    whether the run is approved — and ``modal/entrypoint.py``'s readiness check deliberately uses
    ``find_spec`` rather than a real import so a laptop without ``diffusers`` cannot produce a false
    refusal. A module-scope ``import torch`` here would undo both.
    """
    heavy = {"torch", "diffusers", "peft", "transformers", "optimum", "PIL", "bitsandbytes", "numpy"}
    offenders: list[str] = []
    for node in ast.parse(module.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Import):
            offenders += [a.name for a in node.names if a.name.split(".")[0] in heavy]
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in heavy:
                offenders.append(node.module)
    assert not offenders, (
        f"{module.name} imports {offenders} at module scope; move them inside the function that "
        f"needs them, the way every body in this package already does"
    )


def test_the_stage_modules_import_cleanly_with_no_backend_installed() -> None:
    """The proof that the two rules above buy something: the package imports on a bare CPU box."""
    import importlib

    imported = [m for m in _modules() if m.stem != "__init__"]
    for module in imported:
        importlib.import_module(f"signet_trainer.stages.{module.stem}")
    assert imported, "nothing was imported — this test would pass on an empty package"
    # Deliberately NOT asserting ``"modal" not in sys.modules``: the SDK is a core dependency and
    # another test in the same session may legitimately have imported it already. What matters is
    # that importing THESE modules did not require it, which the loop above proves by succeeding —
    # this env has no diffusers, no peft and no optimum.quanto either.
