"""INFR-01 Wave-0 gate — no Wan params + Anti-Pattern-6 confinement across ``inference/``.

Two source-scan assertions over every ``*.py`` under ``src/signet_trainer/inference/`` (so it
naturally covers modules added by later Phase-4 plans once they land):

  (a) NO Wan-tuned sampling token (``UniPC`` / ``shift`` / ``frames=33`` / ``guidance_scale=5``
      / ``num_inference_steps=50`` / ``shift=4.0``) appears in real code. The LTX re-validated
      set (Euler + STG, guidance 3.0, steps 30) is the only one allowed (T-04-01).
  (b) Anti-Pattern-6: no MODULE-LEVEL ``import modal`` / ``ltx_core`` / ``ltx_trainer`` in
      ``sampler.py`` (function-local + ``TYPE_CHECKING`` imports are allowed — they never run
      on CPU/CI).

The comment/docstring stripper (ported from tests/test_lora.py) means the Wan tokens are only
flagged in executable code — the docstrings here and in sampler.py may legitimately NAME the
forbidden Wan set to explain why it is excluded.
"""

from __future__ import annotations

import re
from pathlib import Path

_INFERENCE_DIR = (
    Path(__file__).resolve().parents[1] / "src" / "signet_trainer" / "inference"
)
_SAMPLER_SRC = _INFERENCE_DIR / "sampler.py"
_MULTI_CONDITION_SRC = _INFERENCE_DIR / "multi_condition.py"
_REFERENCE_VIDEO_SRC = _INFERENCE_DIR / "reference_video.py"

# Wan-tuned tokens that must never appear in an LTX code path (RESEARCH §Canonical Params).
_WAN_TOKENS = ("UniPC", "shift", "frames=33", "guidance_scale=5", "num_inference_steps=50", "shift=4.0")

# --------------------------------------------------------------------------------------------------
# FAMILY SCOPING (2026-08-09) — the bare ``shift`` ban is an LTX-PATH rule, not a repo-wide one.
#
# This gate was written when ``inference/`` was LTX-only, so "the word shift must not appear" was a
# clean proxy for "no Wan sampler contamination". It is no longer clean. TWO families REQUIRE a
# static shift as a locked recipe parameter:
#
#   qwen_edit : METHOD §8 — Qwen-Image-Edit-2511 static shift 3.0, base Qwen-Image static 7.0.
#               Getting this wrong is the documented "training samples look fine but renders are
#               muddy" failure, and the scheduler LIES about it — set_shift() under
#               use_dynamic_shifting=True reports the value you asked for and leaves the sigmas
#               unchanged (measured 2026-08-09: max |sigma delta| = 0.000e+00).
#   wan       : musubi-tuner --discrete_flow_shift 7.0, in the house Wan 2.1 recipe.
#
# So a directory-scoped ban would either block those families or force their sampling parameters to
# live somewhere the gate cannot see — which is exactly what happened by accident:
# ``models/qwen_edit_pipeline.py`` holds the Qwen scheduler pin and is OUTSIDE this scan, while
# H3's sibling (``inference/h3_pipeline_source.py``) is inside it. The gate passed for a reason that
# had nothing to do with correctness.
#
# The fix is to scope by FAMILY rather than by directory, and to make the non-LTX rule STRONGER
# rather than weaker: instead of "the word must not appear", assert "the VALUE must be the family's
# own, and never a Wan value". A family file may say shift; it may not say Wan's shift.
# --------------------------------------------------------------------------------------------------

#: Filename prefixes that mark a module as owned by a non-LTX family.
#:
#: ``wan_`` is present HERE and absent on the qwen branch, deliberately. A carve-out that
#: releases the bare-token ban and pre-authorises musubi's --discrete_flow_shift 7.0 — the exact
#: Wan value this gate exists to keep out — must not ship one commit ahead of the module that
#: justifies it. It lands with runners/wan_musubi.py, and
#: :func:`test_a_family_carve_out_requires_a_module_that_consumes_it` makes that a RULE rather
#: than an intention: any prefix in this tuple must match a real scanned module.
_FAMILY_PREFIXES = ("h3_", "qwen_edit_", "wan_")

#: Wan tokens that stay banned EVERYWHERE, including in family-scoped modules. The bare ``shift``
#: is deliberately absent: it is the token this scoping exists to release.
_WAN_TOKENS_ALWAYS = ("UniPC", "frames=33", "guidance_scale=5", "num_inference_steps=50", "shift=4.0")

#: Static shift values a family may legitimately pin, by family prefix. A literal outside its
#: family's set is refused — including Wan's 4.0, which is what the original token guarded against.
_ALLOWED_SHIFT_VALUES = {
    "qwen_edit_": {"3.0", "7.0"},   # METHOD §8: edit 3.0, base Qwen-Image 7.0
    # musubi --discrete_flow_shift: 7.0 = the Wan 2.1 recipe, 5.0 = the Wan 2.2 A14B recipe
    # (runners/wan_musubi.py, WAN_MUSUBI_RECIPE / WAN22_MUSUBI_RECIPE). One value per
    # recipe; a third literal is a surprise.
    "wan_": {"7.0", "5.0"},
    "h3_": set(),                   # H3 pins no static shift; any literal here is a surprise
}

#: Modules OUTSIDE inference/ that carry sampling parameters and must be scanned anyway. Added
#: because the Qwen scheduler pin lives in models/, and a gate that misses the file holding the
#: parameter is decorative.
#:
#: ⚠ EXTENDED 2026-08-09 for family #4. ``runners/wan_musubi.py`` holds the LOCKED musubi recipe,
#: including ``discrete_flow_shift = 7.0`` — a REAL, REQUIRED Wan parameter. It carries the ``wan_``
#: filename prefix specifically so ``_family_of`` recognises it, and it is listed here so the
#: family-scoped VALUE rule actually reaches it. Without this line the module would sit outside
#: every scan, which is the exact defect ``test_the_qwen_pipeline_module_is_actually_scanned``
#: records: a gate that cannot see the file holding the parameter is decorative. This ADDS coverage;
#: it relaxes nothing.
_EXTRA_SCANNED = (
    "src/signet_trainer/models/qwen_edit_pipeline.py",
    "src/signet_trainer/runners/wan_musubi.py",
    "src/signet_trainer/runners/musubi_toml.py",
)


def _family_of(name: str) -> str | None:
    """The family prefix owning ``name``, or None for an LTX-path module."""
    for prefix in _FAMILY_PREFIXES:
        if name.startswith(prefix):
            return prefix
    return None


def _shift_literals(code: str) -> set[str]:
    r"""Every numeric literal bound to a shift-ish name in executable code.

    Three forms, all of which these modules genuinely use, and each of which an earlier version of
    this pattern missed — every one caught by its own RED self-check rather than by review:

        shift = 3.0                                  bare assignment
        scheduler.shift = 3.0                        attribute
        {"shift": 3.0}                               dict key (quote before the separator)
        discrete_flow_shift = 7.0                    PREFIXED name (underscore is a word char, so
                                                     an anchored [^\w] boundary excluded it)
        QWEN_EDIT_RENDER_SCHEDULER_SHIFT: float = 3.0   UPPERCASE annotated constant — and this is
                                                     the form that holds the REAL pin, so a
                                                     case-sensitive scan reported a clean gate over
                                                     the one line that matters

    Case-insensitive for the last reason. A scanner that silently under-matches is worse than no
    scanner: it reports a clean gate over an unread file.

    A FOURTH form, added 2026-08-12 after review: the CALL.

        scheduler.set_shift(4.0)                     call with a literal
        pipe.scheduler.set_shift(WAN_SHIFT)          call with a symbolic constant

    This is the form the guarded module's own docstring is about, and neither half of the gate could
    see it: the released bare-token ban skips family-prefixed files, and the value scanner above
    requires an ``=`` or a ``:``, so ``set_shift(4.0)`` extracted nothing at all. A Wan-tuned value
    could therefore ship into an inference path with both halves green — the single failure this
    file exists to prevent.

    Symbolic arguments are resolved against numeric constants assigned in the SAME file. A constant
    imported from another module is not resolved and is deliberately not silently ignored either:
    it is returned as its name, so an unrecognised (non-numeric) entry surfaces at the caller rather
    than vanishing.
    """
    pattern = re.compile(
        r"""[\w.]*shift\w*["']?\s*(?::\s*[\w\[\]]+\s*)?=\s*([0-9]+\.?[0-9]*)"""
        r"""|[\w.]*shift\w*["']\s*:\s*([0-9]+\.?[0-9]*)""",
        re.IGNORECASE,
    )
    found: set[str] = set()
    for a, b in pattern.findall(code):
        if a:
            found.add(a)
        if b:
            found.add(b)

    # Same-file numeric constants, so a symbolic call argument can be resolved to its value.
    consts = {
        name: value
        for name, value in re.findall(
            r"""^\s*([A-Za-z_]\w*)\s*(?::\s*[\w\[\]]+\s*)?=\s*([0-9]+\.?[0-9]*)\s*$""",
            code,
            re.MULTILINE,
        )
    }
    for arg in re.findall(
        r"""[\w.]*set_shift\s*\(\s*([^)\s,]+)\s*[,)]""", code, re.IGNORECASE
    ):
        arg = arg.strip()
        if re.fullmatch(r"[0-9]+\.?[0-9]*", arg):
            found.add(arg)
        elif arg in consts:
            found.add(consts[arg])
        elif not arg.isidentifier() or arg.isupper():
            # An unresolved SYMBOL (e.g. imported from another module). Surfaced by name rather
            # than dropped: an allowed-value check that silently sees nothing reports a clean gate.
            found.add(arg)
    return found


def _strip_comments_and_docstrings(src: str) -> str:
    src = re.sub(r'"""(?:.|\n)*?"""', "", src)
    src = re.sub(r"'''(?:.|\n)*?'''", "", src)
    src = re.sub(r"#.*", "", src)
    return src


def _inference_sources() -> list[Path]:
    return sorted(_INFERENCE_DIR.glob("*.py"))


# --------------------------------------------------------------------------------------------------
# (a) no Wan tokens in executable code under inference/
# --------------------------------------------------------------------------------------------------


def test_no_wan_params_in_inference_code() -> None:
    """LTX-path modules keep the total ban; family modules keep a stricter, value-level one.

    ⚠ WIDENED 2026-08-09 to cover ``_EXTRA_SCANNED`` as well as ``inference/``. Test (b) below
    already scanned those files for shift VALUES; this one did not scan them at all, so a
    ``UniPC`` / ``frames=33`` / ``guidance_scale=5`` leak into ``models/qwen_edit_pipeline.py`` or
    ``runners/wan_musubi.py`` was invisible to the whole gate. Both files are clean today (checked
    before widening), so this is coverage added at zero cost — and it means the two scans now agree
    on WHICH FILES exist rather than each knowing about a different set.
    """
    offenders: list[str] = []
    extra = [Path(__file__).resolve().parents[1] / rel for rel in _EXTRA_SCANNED]
    for path in [*_inference_sources(), *(p for p in extra if p.exists())]:
        code = _strip_comments_and_docstrings(path.read_text(encoding="utf-8"))
        family = _family_of(path.name)
        tokens = _WAN_TOKENS if family is None else _WAN_TOKENS_ALWAYS
        for token in tokens:
            if token in code:
                offenders.append(f"{path.name}: {token!r}")
    assert not offenders, f"Wan sampling token(s) leaked into scanned code: {offenders}"


def test_family_modules_pin_only_their_own_shift_values() -> None:
    """A family may say ``shift``; it may NOT say a value that is not its own.

    Strictly stronger than the bare-token ban it replaces. The old rule could only answer "is the
    word present"; this answers "is the VALUE right", which is the question that actually matters —
    Wan's 4.0 in a Qwen sampler is a real defect, and Qwen's own 3.0 is a locked requirement. Both
    were indistinguishable to the token scan.
    """
    scanned: list[str] = []
    offenders: list[str] = []
    paths = list(_inference_sources()) + [
        Path(__file__).resolve().parents[1] / rel for rel in _EXTRA_SCANNED
    ]
    for path in paths:
        if not path.exists():
            continue
        family = _family_of(path.name)
        if family is None:
            continue
        code = _strip_comments_and_docstrings(path.read_text(encoding="utf-8"))
        allowed = _ALLOWED_SHIFT_VALUES.get(family, set())
        for value in _shift_literals(code):
            scanned.append(f"{path.name}:{value}")
            if value not in allowed:
                offenders.append(
                    f"{path.name}: shift literal {value} not in {sorted(allowed) or '{}'} for "
                    f"family {family!r}"
                )
    assert not offenders, (
        "family module pinned a shift value that is not its own — Wan's 4.0 and a stray default are "
        f"both caught here: {offenders}"
    )


def test_the_qwen_pipeline_module_is_actually_scanned() -> None:
    """The file holding the Qwen scheduler pin must be IN scope.

    It lives under models/, not inference/, so the directory-scoped scan missed it entirely — the
    gate passed for a reason unrelated to correctness. A gate that cannot see the file holding the
    parameter it guards is decorative, so the module is named explicitly in ``_EXTRA_SCANNED``.
    """
    target = Path(__file__).resolve().parents[1] / "src/signet_trainer/models/qwen_edit_pipeline.py"
    assert target.exists(), "models/qwen_edit_pipeline.py is gone — update _EXTRA_SCANNED"
    assert "src/signet_trainer/models/qwen_edit_pipeline.py" in _EXTRA_SCANNED
    code = _strip_comments_and_docstrings(target.read_text(encoding="utf-8"))
    assert "shift" in code, (
        "the Qwen pipeline no longer pins a shift in executable code. Either the pin moved (point "
        "_EXTRA_SCANNED at its new home) or it was lost — and losing it is the documented "
        "muddy-render failure, which looks like a model problem rather than a settings one."
    )


def test_the_wan_recipe_module_is_actually_scanned() -> None:
    """The file holding the musubi ``--discrete_flow_shift`` pin must be IN scope.

    The sibling of ``test_the_qwen_pipeline_module_is_actually_scanned``, and it exists for the same
    reason applied to a second family: ``runners/wan_musubi.py`` lives outside ``inference/``, so the
    directory-scoped scan would miss it entirely and the gate would pass over the one line that
    matters. It carries the ``wan_`` prefix so ``_family_of`` classifies it, and it is named in
    ``_EXTRA_SCANNED`` so the value-level rule reaches it — and 7.0 is Wan's OWN value, so this is
    the family scoping doing its job rather than an exemption.
    """
    target = Path(__file__).resolve().parents[1] / "src/signet_trainer/runners/wan_musubi.py"
    assert target.exists(), "runners/wan_musubi.py is gone — update _EXTRA_SCANNED"
    assert "src/signet_trainer/runners/wan_musubi.py" in _EXTRA_SCANNED
    assert _family_of(target.name) == "wan_", (
        "runners/wan_musubi.py must keep its wan_ filename prefix — that prefix is what puts it "
        "under the family-scoped VALUE rule instead of outside every rule."
    )
    code = _strip_comments_and_docstrings(target.read_text(encoding="utf-8"))
    assert _shift_literals(code) == {"7.0"}, (
        "the musubi recipe must pin exactly one shift literal, 7.0 (train_kohya.py:154). Anything "
        f"else is either a lost pin or a foreign value; found {sorted(_shift_literals(code))}."
    )


def test_a_wan_shift_value_in_a_family_module_is_still_refused() -> None:
    """RED self-check: family scoping must not have opened a hole for Wan's 4.0."""
    code = _strip_comments_and_docstrings('shift = 4.0\n')
    assert "shift=4.0" not in code  # the literal-token form is not what saves us here
    assert _shift_literals(code) == {"4.0"}
    assert "4.0" not in _ALLOWED_SHIFT_VALUES["qwen_edit_"], (
        "4.0 became allowed for qwen_edit — that is Wan's value and the whole point of this gate"
    )
    assert "4.0" not in _ALLOWED_SHIFT_VALUES["wan_"], (
        "4.0 became allowed for wan_ — 7.0 is musubi's discrete_flow_shift; 4.0 is the sampling "
        "value the original token ban was written against"
    )


def test_the_shift_literal_scanner_reads_real_forms() -> None:
    """RED self-check: the extractor must catch the forms these modules actually use."""
    for fixture, expected in (
        ("shift = 3.0", {"3.0"}),
        ("scheduler.shift = 3.0", {"3.0"}),
        ("set_shift(x)\nshift=7.0", {"7.0"}),
        # THE CALL FORM — the hole this scanner had until 2026-08-12. Both of these previously
        # extracted NOTHING, so a Wan value reached an inference path with the gate green.
        ("scheduler.set_shift(4.0)", {"4.0"}),
        ("pipe.scheduler.set_shift( 7.0 )", {"7.0"}),
        ("WAN_SHIFT = 4.0\nscheduler.set_shift(WAN_SHIFT)", {"4.0"}),
        ('cfg = {"shift": 3.0}', {"3.0"}),
        ("discrete_flow_shift = 7.0", {"7.0"}),
        ("no_shift_here()", set()),
    ):
        assert _shift_literals(fixture) == expected, f"extractor missed {fixture!r}"


def test_scanner_would_catch_a_wan_token() -> None:
    """RED self-check: the scanner must flag a synthetic UniPC/shift=4.0 fixture."""
    fixture = 'scheduler = "UniPC"\nshift = 4.0  # shift=4.0\n'
    stripped = _strip_comments_and_docstrings(fixture)
    hits = [tok for tok in _WAN_TOKENS if tok in stripped]
    assert "UniPC" in hits and "shift" in hits, (
        "scanner failed to flag a known-bad Wan fixture — the gate is not actually protecting"
    )


def test_a_wan_token_only_in_a_docstring_is_not_flagged() -> None:
    """The stripper must let a docstring NAME the Wan set (as sampler.py's docstring does)."""
    fixture = '"""not the Wan UniPC / shift=4.0 / frames=33 set."""\nx = 1\n'
    stripped = _strip_comments_and_docstrings(fixture)
    assert not any(tok in stripped for tok in _WAN_TOKENS)


# --------------------------------------------------------------------------------------------------
# (b) Anti-Pattern-6 module-level import confinement in sampler.py
# --------------------------------------------------------------------------------------------------

# Column-0 anchored: only MODULE-LEVEL imports match. Indented function-local and
# ``if TYPE_CHECKING:`` imports (which never execute on CPU/CI) are deliberately allowed.
_MODULE_LEVEL_HEAVY_IMPORT = re.compile(
    r"^(?:import|from)\s+(?:modal|ltx_core|ltx_trainer)\b", re.MULTILINE
)


def test_sampler_has_no_module_level_heavy_import() -> None:
    code = _strip_comments_and_docstrings(_SAMPLER_SRC.read_text(encoding="utf-8"))
    hits = _MODULE_LEVEL_HEAVY_IMPORT.findall(code)
    assert not hits, f"Anti-Pattern-6 violation: module-level heavy import in sampler.py: {hits}"


def test_confinement_regex_would_catch_a_top_level_import() -> None:
    """RED self-check: the confinement regex must flag a column-0 heavy import."""
    assert _MODULE_LEVEL_HEAVY_IMPORT.search("from ltx_trainer.x import Y\n")
    # ...but NOT an indented (function-local / TYPE_CHECKING) one.
    assert not _MODULE_LEVEL_HEAVY_IMPORT.search("    from ltx_trainer.x import Y\n")


# --------------------------------------------------------------------------------------------------
# REF-02 (Seam E) — multi_condition.py: no Wan tokens + Anti-Pattern-6 confinement
# --------------------------------------------------------------------------------------------------


def test_multi_condition_is_covered_by_the_inference_scan() -> None:
    """The Seam-E module must be one of the scanned inference sources (not silently skipped)."""
    assert _MULTI_CONDITION_SRC in _inference_sources()


def test_multi_condition_has_no_wan_params() -> None:
    """The multi-condition inference path introduces none of the banned Wan sampling tokens."""
    code = _strip_comments_and_docstrings(_MULTI_CONDITION_SRC.read_text(encoding="utf-8"))
    offenders = [token for token in _WAN_TOKENS if token in code]
    assert not offenders, f"Wan sampling token(s) leaked into multi_condition.py: {offenders}"


def test_multi_condition_has_no_module_level_heavy_import() -> None:
    """Anti-Pattern-6: ltx_core/ltx_trainer/modal imports in multi_condition.py are function-local."""
    code = _strip_comments_and_docstrings(_MULTI_CONDITION_SRC.read_text(encoding="utf-8"))
    hits = _MODULE_LEVEL_HEAVY_IMPORT.findall(code)
    assert not hits, f"Anti-Pattern-6 violation: module-level heavy import in multi_condition.py: {hits}"


# --------------------------------------------------------------------------------------------------
# REF-03 (D-7-BASEVAR) — reference_video.py: no Wan tokens + Anti-Pattern-6 confinement
# --------------------------------------------------------------------------------------------------


def test_reference_video_is_covered_by_the_inference_scan() -> None:
    """The Phase-7 V2V module must be one of the scanned inference sources (not silently skipped)."""
    assert _REFERENCE_VIDEO_SRC in _inference_sources()


def test_reference_video_has_no_wan_params() -> None:
    """The V2V dev single-stage render path introduces none of the banned Wan sampling tokens."""
    code = _strip_comments_and_docstrings(_REFERENCE_VIDEO_SRC.read_text(encoding="utf-8"))
    offenders = [token for token in _WAN_TOKENS if token in code]
    assert not offenders, f"Wan sampling token(s) leaked into reference_video.py: {offenders}"


def test_reference_video_has_no_module_level_heavy_import() -> None:
    """Anti-Pattern-6: ltx_core/ltx_trainer/modal imports in reference_video.py are function-local."""
    code = _strip_comments_and_docstrings(_REFERENCE_VIDEO_SRC.read_text(encoding="utf-8"))
    hits = _MODULE_LEVEL_HEAVY_IMPORT.findall(code)
    assert not hits, f"Anti-Pattern-6 violation: module-level heavy import in reference_video.py: {hits}"


def test_every_runner_module_is_reached_by_some_scan() -> None:
    """No module under runners/ may sit outside BOTH the family scoping and the extra scan.

    ``runners/musubi_toml.py`` did exactly that: it is not under ``inference/``, carries no
    ``wan_`` prefix so ``_family_of`` returns None for it, and was absent from ``_EXTRA_SCANNED``.
    It is clean today, but nothing kept it so — and it is the module that WRITES the sampling
    config, which makes it the single most valuable place for a Wan token to land unnoticed.

    A gate that happens to be satisfied is not a gate. This asserts coverage rather than
    cleanliness, so a new runner module cannot be added into the blind spot.
    """
    runners = sorted(
        (Path(__file__).resolve().parents[1] / "src/signet_trainer/runners").glob("*.py")
    )
    assert runners, "no runner modules found — did the package move?"
    uncovered = []
    for path in runners:
        if path.name == "__init__.py":
            continue
        rel = f"src/signet_trainer/runners/{path.name}"
        covered = rel in _EXTRA_SCANNED or _family_of(path.name) is not None
        if not covered:
            uncovered.append(rel)
    assert not uncovered, (
        f"runner module(s) reached by no Wan-token scan: {uncovered}. Either give the module a "
        f"family prefix from {_FAMILY_PREFIXES} so the family scoping applies, or add it to "
        f"_EXTRA_SCANNED."
    )


def test_a_family_carve_out_requires_a_module_that_consumes_it() -> None:
    """Every prefix in ``_FAMILY_PREFIXES`` must match a real scanned module. No prefix may ship
    ahead of the code that justifies it.

    THE FAILURE THIS PREVENTS, which actually happened. The ``wan_`` carve-out shipped on the
    qwen_edit branch, where no ``wan_``-prefixed module existed anywhere. It did two things at once
    for a family that was not there: released the bare-token ban for that filename prefix, and
    pre-authorised ``7.0`` — musubi's ``--discrete_flow_shift``, i.e. the exact Wan value this whole
    file exists to keep out of an inference path. A later branch adding ``inference/wan_sampler.py``
    would have inherited a pre-opened door nobody reviewed.

    A carve-out is a RELAXATION. Relaxations must arrive with the thing that needs them, and the
    only reliable way to enforce that is to make an orphan prefix fail here — where it costs a test
    run — rather than in review, where it costs an audit pass and a reviewer's attention.

    Note this is not the same as requiring every family to have a module: it requires every
    DECLARED PREFIX to have one. Delete the module, and the prefix must go with it.
    """
    extra = [Path(__file__).resolve().parents[1] / rel for rel in _EXTRA_SCANNED]
    scanned = [
        path.name
        for path in [*_inference_sources(), *(q for q in extra if q.exists())]
    ]
    for prefix in _FAMILY_PREFIXES:
        assert any(name.startswith(prefix) for name in scanned), (
            f"_FAMILY_PREFIXES declares {prefix!r} but no scanned module has that prefix. The "
            f"carve-out releases the bare-token ban and pre-authorises "
            f"{sorted(_ALLOWED_SHIFT_VALUES.get(prefix, set()))} for a file that does not exist. "
            f"Scanned: {sorted(scanned)}"
        )
    for prefix in _ALLOWED_SHIFT_VALUES:
        assert prefix in _FAMILY_PREFIXES, (
            f"_ALLOWED_SHIFT_VALUES declares {prefix!r}, which is not a family prefix — the value "
            f"allowance would never be consulted, so it reads as a reviewed decision while doing "
            f"nothing."
        )
