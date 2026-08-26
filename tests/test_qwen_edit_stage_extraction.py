"""The ``qwen_edit`` stage extraction is a MOVE, and this file is what earns that word.

The three stages used to be inlined inside ``@app.function``-decorated functions in
``modal/fns.py``; their bodies now live in ``stages/qwen_edit.py`` and ``fns.py`` keeps three thin
gated wrappers. The whole value of that split is that the metered path is UNCHANGED — a local
runner drives the same order of operations rather than a second implementation that drifts from it
— so "unchanged" has to be proved rather than asserted.

Shape checks alone cannot prove it. Every one of "the decorators are identical", "the parameter
names match", "the defaults are None/cuda" can hold while a moved statement quietly diverged. So
the load-bearing test here is :func:`test_each_moved_body_is_the_base_revision_body`: it reads the
BASE revision's three stages out of ``tests/fixtures/qwen_edit_stage_bodies_base.txt``, applies the
ENUMERATED substitutions to them, and compares ``ast.dump`` against the extracted bodies. Any other
difference — a re-ordered call, a dropped guard, an "improved" f-string — fails it.

The base is VENDORED, not recovered with ``git show``: this repo squash-merges, so the sha the
bodies came from is expected to become unreachable, and a parity test that started skipping when
that happened would go quiet exactly once and never come back. The fixture's own header carries the
provenance and the regeneration command;
:func:`test_the_vendored_base_still_matches_git_when_the_sha_is_reachable` cross-checks it against
history for as long as history has it, so the fixture cannot be quietly edited to make a test pass.

⚠ Imports of ``signet_trainer.modal.*`` are LAZY or absent here, and ``modal/fns.py`` is never
imported at all: CI HAS the Modal SDK installed (``pyproject.toml`` declares ``modal>=1.5,<2`` as a
CORE dependency), but importing ``modal/fns.py`` builds the app graph and eagerly resolves every
``Secret.from_name``. It is read as TEXT and via ``ast`` — the
``tests/test_h3_preprocess_wiring.py`` convention.
"""

from __future__ import annotations

import ast
import inspect
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_FNS_REL = "src/signet_trainer/modal/fns.py"
_FNS = REPO_ROOT / _FNS_REL
_STAGE = REPO_ROOT / "src" / "signet_trainer" / "stages" / "qwen_edit.py"

#: The revision the bodies were extracted FROM — ``main`` + PR #92, the parent of the extraction
#: commit. Named here only for messages and for the git cross-check below; the comparison itself
#: reads the vendored fixture, so it survives that sha being squash-merged out of existence.
_BASE_REV = "a800dfa"

#: The three stages as they stood at ``_BASE_REV``, decorator through end of body. See the file's
#: own header for provenance and the regeneration command.
_BASE_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "qwen_edit_stage_bodies_base.txt"

#: ``fns.py`` name -> the stage function the body moved to.
_STAGES = {
    "qwen_edit_preprocess": "run_qwen_edit_preprocess",
    "qwen_edit_train": "run_qwen_edit_train",
    "qwen_edit_sample": "run_qwen_edit_sample",
}

# ==================================================================================================
# THE ENUMERATED SUBSTITUTIONS. This block IS the specification of what the move was allowed to
# change; everything else is required to be byte-identical in AST terms.
# ==================================================================================================

#: The three Volume mount constants became fields of the ``QwenEditRoots`` parameter.
_MOUNTS = {
    "WEIGHTS_DIR": "weights",
    "DATASET_DIR": "dataset",
    "CHECKPOINTS_DIR": "checkpoints",
}

#: Deliberately EMPTY. The helpers these bodies share with the H3 stages -- ``_h3_manifest_rows``,
#: ``_h3_open_reference_image``, ``_h3_output_rel`` and the source -> output-key registry -- moved to
#: Modal-free modules (``prep/manifest.py``, ``data/source_keys.py``) in the same PR, so the stage
#: IMPORTS them under the names the bodies already used and ``modal/fns.py`` imports the same
#: objects for its own call sites. One definition, two callers, no renaming: those statements are
#: byte-identical to the base revision and need no entry here. Kept as an explicit empty table
#: rather than deleted, because "no name substitutions" is a claim the parity test should state.
_THREADED: dict[str, str] = {}

#: ``<vol>.commit()`` / ``<vol>.reload()`` became caller-supplied callbacks. On Modal the wrapper
#: passes the Volume's own bound method, so the CALL is the same call at the same point.
_VOLUME_CALLBACKS = {
    ("dataset_vol", "commit"): "commit",
    ("checkpoints_vol", "commit"): "commit",
    ("checkpoints_vol", "reload"): "reload",
}

#: The one genuinely NEW statement, and it is a no-op on Modal (``quantize_stage_device`` is None
#: there). It exists because ``quantize_qwen_edit``'s second pass runs on whatever device each leaf
#: is already on, so a STAGED quantize leaves the model entirely on the host
#: (``models/qwen_edit_loader.py:932-938``, ``:944-945``).
_STAGED_TO_CUDA = 'if quantize_stage_device is not None:\n    transformer.to("cuda")\n'


def _base_source() -> str:
    """The three stages as they stood at ``_BASE_REV``, read from the vendored fixture.

    No ``git`` here, and no skip path: the comparison must still run in a checkout whose history no
    longer contains the base sha, which is the normal outcome of a squash merge.
    """
    assert _BASE_FIXTURE.is_file(), (
        f"{_BASE_FIXTURE.relative_to(REPO_ROOT)} is missing. It is the only record of what the "
        f"qwen_edit stage bodies looked like before the extraction; without it the parity test "
        f"below has nothing to compare against."
    )
    return _BASE_FIXTURE.read_text(encoding="utf-8")


def _fn(source: str, name: str) -> ast.FunctionDef:
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"no top-level function {name!r}")


def _wrapper(name: str) -> ast.FunctionDef:
    return _fn(_FNS.read_text(encoding="utf-8"), name)


def _stage_fn(name: str) -> ast.FunctionDef:
    return _fn(_STAGE.read_text(encoding="utf-8"), name)


class _ApplySubstitutions(ast.NodeTransformer):
    """Rewrite the BASE body into what the enumerated substitutions say it must become."""

    def __init__(self, *, gate_device: bool, stage_device: bool) -> None:
        self._gate_device = gate_device
        self._stage_device = stage_device

    def visit_Name(self, node: ast.Name) -> ast.AST:  # noqa: N802 — ast API
        if node.id in _MOUNTS:
            return ast.copy_location(
                ast.Attribute(
                    value=ast.Name(id="roots", ctx=ast.Load()),
                    attr=_MOUNTS[node.id],
                    ctx=node.ctx,
                ),
                node,
            )
        if node.id in _THREADED:
            return ast.copy_location(ast.Name(id=_THREADED[node.id], ctx=node.ctx), node)
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:  # noqa: N802 — ast API
        key = (getattr(node.value, "id", None), node.attr)
        if key in _VOLUME_CALLBACKS:
            return ast.copy_location(ast.Name(id=_VOLUME_CALLBACKS[key], ctx=node.ctx), node)
        self.generic_visit(node)
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:  # noqa: N802 — ast API
        self.generic_visit(node)
        called = getattr(node.func, "id", None)
        if self._gate_device and called == "run_qwen_edit_arch_gate":
            # the gate's device is the ONLY one that becomes a parameter; in train this splits the
            # single ``device = "cuda"`` binding so ``QwenEditStrategy`` keeps the real device.
            for keyword in node.keywords:
                if keyword.arg == "device":
                    keyword.value = ast.Name(id="gate_device", ctx=ast.Load())
        if (
            self._stage_device
            and called == "quantize_qwen_edit"
            and getattr(node.args[0] if node.args else None, "id", None) == "transformer"
        ):
            node.keywords.append(
                ast.keyword(arg="stage_device", value=ast.Name(id="quantize_stage_device", ctx=ast.Load()))
            )
        return node


def _is_config_load_import(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.ImportFrom)
        and stmt.module == "signet_trainer.config.load"
        and [a.name for a in stmt.names] == ["load_config_from_text"]
    )


def _is_config_assign(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Assign)
        and [getattr(t, "id", None) for t in stmt.targets] == ["config"]
        and isinstance(stmt.value, ast.Call)
        and getattr(stmt.value.func, "id", None) == "load_config_from_text"
    )


def _is_family_assert(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, ast.If) or not isinstance(stmt.test, ast.Compare):
        return False
    left, ops, comparators = stmt.test.left, stmt.test.ops, stmt.test.comparators
    return (
        isinstance(ops[0], ast.NotEq)
        and isinstance(left, ast.Attribute)
        and left.attr == "family"
        and isinstance(comparators[0], ast.Constant)
        and comparators[0].value == "qwen_edit"
    )


def _docstring_and_statements(node: ast.FunctionDef) -> tuple[str, list[ast.stmt]]:
    """Split a function into its docstring and its EXECUTABLE statements."""
    head = node.body[0]
    assert isinstance(head, ast.Expr) and isinstance(head.value, ast.Constant), (
        f"{node.name} lost its docstring"
    )
    assert isinstance(head.value.value, str)
    return head.value.value, node.body[1:]


def _expected_body(name: str) -> list[ast.stmt]:
    """The BASE body's statements with the enumerated substitutions applied — nothing else."""
    base = _fn(_base_source(), name)
    # ``gate_device`` exists on preprocess and train only: sample is refused locally in v1 (there is
    # nothing to gate on a CPU for a render), so its arch gate keeps the body's own ``device``.
    substitutions = _ApplySubstitutions(
        gate_device=name in ("qwen_edit_preprocess", "qwen_edit_train"),
        stage_device=name == "qwen_edit_train",
    )
    body = [substitutions.visit(stmt) for stmt in _docstring_and_statements(base)[1]]

    if name in ("qwen_edit_train", "qwen_edit_sample"):
        # ``load_config_from_text`` + the family assert stay in the Modal WRAPPER: re-validating a
        # recipe that crossed the boundary by value is a property of that boundary, not of the body.
        for predicate, what in (
            (_is_config_load_import, "the load_config_from_text import"),
            (_is_config_assign, "the config = load_config_from_text(...) assignment"),
            (_is_family_assert, "the model.family assert"),
        ):
            hits = [i for i, stmt in enumerate(body) if predicate(stmt)]
            assert len(hits) == 1, f"expected exactly one of {what} in {name}, found {len(hits)}"
            del body[hits[0]]

    if name == "qwen_edit_train":
        quantize = [
            i
            for i, stmt in enumerate(body)
            if isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and getattr(stmt.value.func, "id", None) == "quantize_qwen_edit"
        ]
        assert len(quantize) == 1, f"expected one quantize_qwen_edit statement, found {len(quantize)}"
        body[quantize[0] + 1 : quantize[0] + 1] = ast.parse(_STAGED_TO_CUDA).body

    return body


# ==================================================================================================
# (0) The vendored base is intact, and is really what history says it was.
# ==================================================================================================


def test_the_vendored_base_holds_all_three_stages_with_their_decorators() -> None:
    """A truncated fixture must fail loudly here, not silently shrink the parity comparison."""
    tree = ast.parse(_base_source())
    found = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    assert found == ["qwen_edit_preprocess", "qwen_edit_train", "qwen_edit_sample"], (
        f"{_BASE_FIXTURE.name} must hold exactly the three qwen_edit stages, in stage order; "
        f"found {found}"
    )
    assert set(found) == set(_STAGES), "the fixture and the stage map disagree about the stages"
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            assert len(node.decorator_list) == 1, (
                f"{node.name} was vendored without its ``@app.function`` decorator — the "
                f"decorator-identity test compares against it"
            )
            assert len(node.body) > 20, (
                f"{node.name}'s vendored body is {len(node.body)} statements; the slice is wrong"
            )


def test_the_vendored_base_still_matches_git_when_the_sha_is_reachable() -> None:
    """Cross-check the fixture against history — for as long as history still has the sha.

    This is the ONE test allowed to skip, and it is a bonus rather than the guard: it catches a
    fixture edited to make the parity test pass, which is exactly what ``tests/fixtures/README.md``
    forbids. Once ``_BASE_REV`` is squash-merged out of existence the cross-check goes away and the
    vendored text stands alone — which is the whole reason it was vendored.
    """
    proc = subprocess.run(  # noqa: S603 — fixed argv, no shell
        ["git", "show", f"{_BASE_REV}:{_FNS_REL}"],  # noqa: S607
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if proc.returncode != 0:
        pytest.skip(
            f"{_BASE_REV} is no longer reachable ({proc.stderr.strip()!r}) — expected after a "
            f"squash merge; {_BASE_FIXTURE.name} is the record now"
        )
    live = proc.stdout
    for name in _STAGES:
        node = _fn(live, name)
        lines = live.splitlines(keepends=True)
        segment = "".join(lines[node.decorator_list[0].lineno - 1 : node.end_lineno]).rstrip("\n")
        assert segment in _base_source(), (
            f"{_BASE_FIXTURE.name}'s {name} is not byte-identical to {_BASE_REV}'s. Either the "
            f"fixture was edited — which retires the parity guard rather than satisfying it — or "
            f"it needs a deliberate regeneration (the command is in the fixture's header)."
        )


# ==================================================================================================
# (1) The gate did not move.
# ==================================================================================================


@pytest.mark.parametrize("name", sorted(_STAGES))
def test_the_decorator_is_byte_identical_to_the_base_revision(name: str) -> None:
    """The ``@app.function`` block — image, mounts, secrets, RAM, timeout, retries — is untouched.

    A refactor that "tidied" a decorator would change what the metered container IS while claiming
    to change only where the code lives. This compares the raw TEXT, not the AST, so a re-flowed
    argument or a dropped comment fails too.
    """
    base = _base_source()
    for source, label in ((base, _BASE_REV), (_FNS.read_text(encoding="utf-8"), "HEAD")):
        node = _fn(source, name)
        assert len(node.decorator_list) == 1, f"{label}: {name} must carry exactly one decorator"
    base_node, head_node = _fn(base, name), _fn(_FNS.read_text(encoding="utf-8"), name)

    def _text(source: str, node: ast.FunctionDef) -> str:
        lines = source.split("\n")
        return "\n".join(lines[node.decorator_list[0].lineno - 1 : node.lineno])

    assert _text(base, base_node) == _text(_FNS.read_text(encoding="utf-8"), head_node), (
        f"{name}'s decorator + signature changed. PR-A is a body move: the gate, the image, the "
        f"Volume mounts, the secrets, the RAM request and the timeout are exactly what they were "
        f"at {_BASE_REV}."
    )


@pytest.mark.parametrize(("name", "stage"), sorted(_STAGES.items()))
def test_the_wrapper_calls_the_stage_exactly_once_and_imports_nothing_heavy(
    name: str, stage: str
) -> None:
    """Each ``@app.function`` is now a wrapper whose only real work is one call into ``stages/``."""
    wrapper = _wrapper(name)
    calls = [
        node
        for node in ast.walk(wrapper)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) in set(_STAGES.values())
    ]
    assert [c.func.id for c in calls] == [stage], (  # type: ignore[union-attr]
        f"{name} must call {stage} exactly once and no other stage body; found "
        f"{[getattr(c.func, 'id', None) for c in calls]}"
    )

    heavy = {"torch", "diffusers", "peft", "transformers", "optimum"}
    offenders: list[str] = []
    for node in ast.walk(wrapper):
        if isinstance(node, ast.Import):
            offenders += [a.name for a in node.names if a.name.split(".")[0] in heavy]
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in heavy:
                offenders.append(node.module)
    assert not offenders, (
        f"{name} still imports {offenders} — the wrapper builds roots, hands over the commit "
        f"callbacks and calls the stage; every backend import belongs to the body that moved"
    )


# ==================================================================================================
# (2) The seam is the same shape the Modal function was.
# ==================================================================================================


def test_the_preprocess_stage_keeps_every_parameter_required_and_keyword_only() -> None:
    """All seventeen survive as REQUIRED keyword-only names, plus the enumerated seam parameters.

    ``fns.py``'s own contract: "with no defaults a threading gap is a ``TypeError`` at dispatch,
    before a container is even allocated, instead of a silent wrong default inside a paid one". A
    default added during the move would move that failure inside the paid container.
    """
    from signet_trainer.stages.qwen_edit import run_qwen_edit_preprocess

    modal_params = [a.arg for a in _wrapper("qwen_edit_preprocess").args.args]
    assert len(modal_params) == 17, modal_params

    signature = inspect.signature(run_qwen_edit_preprocess)
    assert not [
        p for p in signature.parameters.values() if p.kind is not p.KEYWORD_ONLY
    ], "every stage parameter is keyword-only, so a positional threading mistake cannot compile"

    seam = {"roots", "commit", "gate_device"}
    assert set(signature.parameters) == set(modal_params) | seam, (
        "the stage's parameter set must be the Modal function's plus exactly the seam parameters; "
        f"extra={set(signature.parameters) - set(modal_params) - seam}, "
        f"missing={set(modal_params) | seam - set(signature.parameters)}"
    )

    required = {"roots", *modal_params}
    defaulted = {n for n, p in signature.parameters.items() if p.default is not p.empty}
    assert defaulted == {"commit", "gate_device"}, (
        f"only the two seam parameters that have a Modal-equivalent default may carry one; "
        f"{defaulted - {'commit', 'gate_device'}} must stay required, and "
        f"{required & defaulted} acquired a default it must not have"
    )


def test_the_defaults_make_the_modal_call_the_call_it_always_was() -> None:
    """``quantize_stage_device=None`` and ``gate_device="cuda"`` are what make the move a move.

    The Modal wrappers pass NEITHER, so the arch gate still loads to ``"cuda"`` and
    ``quantize_qwen_edit`` is still called with exactly ``(transformer, what=...)`` — the staged
    path, and the ``transformer.to("cuda")`` that only a staged quantize needs, are unreachable.
    """
    from signet_trainer.stages.qwen_edit import (
        _noop,
        run_qwen_edit_preprocess,
        run_qwen_edit_sample,
        run_qwen_edit_train,
    )

    train_names = set(inspect.signature(run_qwen_edit_train).parameters)
    assert train_names == {
        "config", "roots", "checkpoints_vol", "commit", "gate_device", "quantize_stage_device"
    }, (
        f"run_qwen_edit_train's seam drifted: {sorted(train_names)}. The shared helpers are "
        f"IMPORTED by the stage, not threaded through its signature."
    )
    train = inspect.signature(run_qwen_edit_train).parameters
    assert train["quantize_stage_device"].default is None
    assert train["gate_device"].default == "cuda"
    assert train["checkpoints_vol"].default is None, (
        "train_loop's documented off-Modal case is checkpoints_vol=None (train/loop.py guards it "
        "four times); the default has to BE that case"
    )
    assert inspect.signature(run_qwen_edit_preprocess).parameters["gate_device"].default == "cuda"

    for fn, callbacks in (
        (run_qwen_edit_preprocess, ("commit",)),
        (run_qwen_edit_train, ("commit",)),
        (run_qwen_edit_sample, ("commit", "reload")),
    ):
        for callback in callbacks:
            assert inspect.signature(fn).parameters[callback].default is _noop, (
                f"{fn.__name__}'s {callback} must default to the no-op: off Modal there is no "
                f"Volume to publish to, and the Modal wrapper overrides it with the real method"
            )


@pytest.mark.parametrize("name", sorted(_STAGES))
def test_the_wrapper_hands_over_the_real_volume_callbacks(name: str) -> None:
    """On Modal ``commit`` / ``reload`` are the Volume's own bound methods, not something new."""
    source = _FNS.read_text(encoding="utf-8")
    call = next(
        node
        for node in ast.walk(_fn(source, name))
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) in set(_STAGES.values())
    )
    handed = {
        kw.arg: ast.unparse(kw.value) for kw in call.keywords if kw.arg in ("commit", "reload")
    }
    expected = {
        "qwen_edit_preprocess": {"commit": "dataset_vol.commit"},
        "qwen_edit_train": {"commit": "checkpoints_vol.commit"},
        "qwen_edit_sample": {"commit": "checkpoints_vol.commit", "reload": "checkpoints_vol.reload"},
    }[name]
    assert handed == expected, (
        f"{name} must hand the stage the Volume's own methods ({expected}); commit-or-vanish is a "
        f"property of the Volume and the body can no longer name one"
    )


# ==================================================================================================
# (3) THE PARITY TEST — the one that earns the word "move".
# ==================================================================================================


@pytest.mark.parametrize(("name", "stage"), sorted(_STAGES.items()))
def test_each_moved_body_is_the_base_revision_body(name: str, stage: str) -> None:
    """``ast.dump`` of the base body + the enumerated substitutions == the extracted body.

    Line numbers and formatting are excluded (``ast.dump`` without attributes) because the move
    re-indents nothing and re-flows nothing; everything that is not in the substitution table at the
    top of this file — a re-ordered call, a dropped guard, an "improved" message — fails here.
    """
    expected = _expected_body(name)
    actual = _docstring_and_statements(_stage_fn(stage))[1]

    expected_dump = [ast.dump(stmt) for stmt in expected]
    actual_dump = [ast.dump(stmt) for stmt in actual]
    if expected_dump != actual_dump:
        for index, (want, got) in enumerate(zip(expected_dump, actual_dump)):
            if want != got:
                raise AssertionError(
                    f"{stage} diverges from {_BASE_REV}'s {name} at statement {index}:\n"
                    f"  expected: {ast.unparse(expected[index])[:400]}\n"
                    f"  actual:   {ast.unparse(actual[index])[:400]}"
                )
        raise AssertionError(
            f"{stage} has {len(actual)} statements; {_BASE_REV}'s {name} normalises to "
            f"{len(expected)}. A statement was added or dropped beyond the enumerated ones."
        )


@pytest.mark.parametrize(("name", "stage"), sorted(_STAGES.items()))
def test_each_moved_docstring_keeps_every_word_and_only_appends_the_seam_note(
    name: str, stage: str
) -> None:
    """The prose moved with the body: the base docstring is a PREFIX of the extracted one.

    ``modal/fns.py`` documents every invariant it obeys, and those paragraphs describe the BODY —
    the strict order, the residency discipline, the two-budget trap, the orientation ruling. They
    belong wherever the statements are. The only permitted addition is the OFF-MODAL SEAM paragraph
    that names the new parameters; nothing may be deleted or reworded.
    """
    base_doc = _docstring_and_statements(_fn(_base_source(), name))[0]
    stage_doc = _docstring_and_statements(_stage_fn(stage))[0]
    assert stage_doc.startswith(base_doc.rstrip()), (
        f"{stage}'s docstring is no longer {_BASE_REV}'s {name} docstring with a seam note "
        f"appended — prose that documents the body must move with it, unedited"
    )
    assert "OFF-MODAL SEAM" in stage_doc[len(base_doc.rstrip()) :], (
        f"{stage} must document the parameters the split introduced, in the paragraph the other "
        f"two stages use"
    )


def test_the_only_new_statement_is_the_staged_quantize_guard_and_modal_never_takes_it() -> None:
    """The one statement PR-A adds is guarded on a parameter the Modal wrappers never pass."""
    guard = next(
        node
        for node in ast.walk(_stage_fn("run_qwen_edit_train"))
        if isinstance(node, ast.If) and "quantize_stage_device" in ast.unparse(node.test)
    )
    assert ast.dump(guard) == ast.dump(ast.parse(_STAGED_TO_CUDA).body[0]), (
        "the staged-quantize residency fix must stay exactly this shape: a bare "
        "``transformer.to('cuda')`` under ``quantize_stage_device is not None``. Anything else is "
        "a behaviour change hiding inside a refactor."
    )
    wrapper_call = next(
        node
        for node in ast.walk(_wrapper("qwen_edit_train"))
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "run_qwen_edit_train"
    )
    assert "quantize_stage_device" not in {kw.arg for kw in wrapper_call.keywords}, (
        "qwen_edit_train must not pass quantize_stage_device — the default None is what keeps the "
        "Modal quantize call byte-identical and this branch unreachable"
    )


@pytest.mark.parametrize("name", sorted(_STAGES))
def test_the_stage_body_no_longer_names_a_mount_or_a_volume(name: str) -> None:
    """No mount constant and no Volume survives in the extracted bodies — that is the seam.

    The docstring is excluded: its prose still SAYS ``checkpoints_vol.commit()`` because it explains
    what the callback is on Modal, and prose that argues for a rule is not a violation of it.
    """
    body = "\n".join(
        ast.unparse(stmt) for stmt in _docstring_and_statements(_stage_fn(_STAGES[name]))[1]
    )
    for banned in (*_MOUNTS, "dataset_vol", "checkpoints_vol.commit", "checkpoints_vol.reload"):
        assert banned not in body, (
            f"{_STAGES[name]} still names {banned!r}. Every mount is a ``roots`` field and every "
            f"commit is a callback; a body that can still reach a Volume is not off-Modal-able."
        )

def test_the_shared_helpers_are_imported_by_both_callers_not_threaded_between_them() -> None:
    """One definition of each, in a Modal-free home, imported by the stage AND by ``modal/fns.py``.

    They used to live in ``modal/fns.py`` and be passed into the stage as parameters, because two
    H3 structural tests AST-require real nodes and a re-export satisfies neither. Relocating them
    satisfies those tests by moving what they scan, and it deletes the threading: a parameter whose
    only ever argument is one fixed function is a seam that does not seam anything.
    """
    import signet_trainer.stages.qwen_edit as stage_mod

    from signet_trainer.data.source_keys import PRECOMPUTED_SOURCE_OUTPUT_KEYS
    from signet_trainer.prep.manifest import _h3_manifest_rows, _h3_open_reference_image

    assert stage_mod._h3_manifest_rows is _h3_manifest_rows
    assert stage_mod._h3_open_reference_image is _h3_open_reference_image
    assert stage_mod._PRECOMPUTED_SOURCE_OUTPUT_KEYS is PRECOMPUTED_SOURCE_OUTPUT_KEYS

    fns_src = _FNS.read_text(encoding="utf-8")
    for module in ("signet_trainer.prep.manifest", "signet_trainer.data.source_keys"):
        assert module in fns_src, (
            f"modal/fns.py must import from {module} — its H3 stages call the same helpers, and a "
            f"second definition is the drift the relocation exists to prevent"
        )
    for wrapper in _STAGES:
        body = ast.unparse(_wrapper(wrapper))
        for gone in ("manifest_rows=", "open_image=", "qwen_output_rel=", "source_output_keys="):
            assert gone not in body, f"{wrapper} still threads {gone!r} into the stage"
