"""03-07 regression: every GPU Modal function must declare a KNOWN GPU image.

The app's DEFAULT image is code-only (no torch/ltx-core/peft/diffusers) — the heavy deps live on the
per-family GPU images. A ``@app.function(gpu=...)`` that forgets ``image=`` spins up an A100 and then
dies at ``import torch`` (metered spend for a guaranteed ImportError). ``train`` and ``sample`` both
shipped without it (03-06 was structurally tested, never launched). CPU source scan — zero spend.

Phase 10 (H3-07) widened this from the single hardcoded ``image=gpu_image`` substring to a KNOWN-IMAGE
SET, because the guard now covers TWO GPU image families:

  * ``gpu_image``    — the LTX-2.3 family (ltx-core / ltx-trainer / ltx-pipelines at LTX2_COMMIT_SHA)
  * ``h3_gpu_image`` — the MiniMax-H3 family (diffusers at DIFFUSERS_SHA)

It is a SET, deliberately NOT a per-function exemption list. The whole point of the test is that a
``gpu=`` with no image boots a GPU and dies at import, and that must stay true for H3 too — so a new
family widens the set by one name, and never earns a function-level opt-out. A ``gpu=`` paired with a
non-GPU image (e.g. the CPU ``download_image``) is just as fatal and is flagged the same way.
"""

from __future__ import annotations

import re
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src" / "signet_trainer" / "modal"
_FNS = _SRC / "fns.py"
_APP = _SRC / "app.py"

#: The GPU image families a ``gpu=`` function may declare. Widen by ONE NAME when a new model family
#: gets its own image; never add a per-function exemption.
#:
#: Phase 11 widened it by exactly one, as designed: ``qwen_gpu_image`` — the Qwen-Image-Edit family
#: (diffusers at ``QWEN_DIFFUSERS_SHA`` + transformers at ``QWEN_TRANSFORMERS_VERSION`` +
#: ``optimum-quanto`` for the locked qfloat8 recipe). It is a THIRD image rather than a widening of
#: ``h3_gpu_image`` because the two families pin DIFFERENT diffusers SHAs — h3's for
#: ``MiniMaxH3Transformer3DModel``, qwen's for the ``QwenImageEditPlus`` surface every transcribed
#: line citation in ``conditioning/qwen_edit_geometry.py`` / ``models/qwen_edit_loader.py`` /
#: ``prep/qwen_edit_encode.py`` was measured against. One image cannot carry two SHAs, and
#: re-pinning h3's would risk a working path for build convenience.
#: ⚠ WIDENED for family #4 (2026-08-09). ``wan_musubi_image`` is the musubi-tuner runner image: it
#: is the ONLY entry here built on python 3.10 (train_kohya.py:24) and the only one that
#: DELIBERATELY omits the pydantic-v2 config-loader closure, because it carries musubi's
#: ``pydantic==1.10.13`` instead. Adding it is a widening of the ALLOWLIST, not of the RULE — the
#: rule ("a gpu= function must name one of these") is unchanged, and the companion test below still
#: requires every name here to be a real module-level image in app.py, so a typo cannot buy a pass.
#: ⚠ WIDENED again for LTX-2.5 Stage 1 (issue #53). ``ltx25_gpu_image`` is NOT a new family — it is
#: a second GENERATION of the same ``ltx`` family, built as a PARALLEL image (LTX25_STAGE1_DESIGN.md
#: §0/§3): ``model.family`` stays ``"ltx"`` for both 2.3 and 2.5, and the discriminator that selects
#: this image is ``model.ltx_generation``, read at the entrypoint dispatch (never sniffed from the
#: checkpoint — the image graph builds at module-import time, before any GPU container exists).
_KNOWN_GPU_IMAGES = ("gpu_image", "h3_gpu_image", "qwen_gpu_image", "wan_musubi_image", "ltx25_gpu_image")

# Each @app.function(...) decorator paired with its function name. The decorators contain no nested
# parens (only {}/[] for volumes/secrets), so a non-greedy match to the first ')' is safe.
_DECORATOR_RE = re.compile(r"@app\.function\((.*?)\)\s*\ndef\s+(\w+)", re.DOTALL)


def _blocks(src: str) -> list[tuple[str, str]]:
    """Every ``(decorator_args, function_name)`` pair in ``src``."""
    return _DECORATOR_RE.findall(src)


def _offenders(src: str) -> list[str]:
    """Names of ``gpu=`` functions that do not declare an image from ``_KNOWN_GPU_IMAGES``."""
    offenders = []
    for args, name in _blocks(src):
        # Strip line comments so prose like "intentionally NO gpu=" doesn't count as a real kwarg.
        args_nc = re.sub(r"#.*", "", args)
        if "gpu=" not in args_nc:
            continue
        declared = set(re.findall(r"image=(\w+)", args_nc))
        if not declared & set(_KNOWN_GPU_IMAGES):
            offenders.append(name)
    return offenders


def test_all_gpu_functions_set_a_known_gpu_image() -> None:
    src = _FNS.read_text(encoding="utf-8")
    assert _blocks(src), "expected @app.function decorators in fns.py"
    offenders = _offenders(src)
    assert not offenders, (
        f"GPU function(s) missing a known GPU image {_KNOWN_GPU_IMAGES} — they would boot a GPU then "
        f"fail at import torch on the code-only default image: {offenders}"
    )


def test_known_gpu_images_are_actually_defined_in_app() -> None:
    """The set must name REAL images — otherwise it silently widens into a rubber stamp."""
    app_src = _APP.read_text(encoding="utf-8")
    missing = [
        name for name in _KNOWN_GPU_IMAGES if not re.search(rf"^{name} = \(", app_src, re.MULTILINE)
    ]
    assert not missing, f"_KNOWN_GPU_IMAGES names not defined in app.py: {missing}"


def test_h3_diffusers_pin_is_a_literal_40_hex_sha() -> None:
    """H3-07 supply chain: ``diffusers`` is git-installed at a LITERAL pinned SHA, never ``main``.

    The install line INTERPOLATES the ``DIFFUSERS_SHA`` constant (the same single-source-of-truth
    shape as ``LTX2_COMMIT_SHA``'s ``git checkout {LTX2_COMMIT_SHA}``), so this asserts the two halves
    that together make the effective URL tamper-evident: the constant is a literal 40-hex SHA, and the
    git+https line is pinned to that constant rather than to a moving ref.
    """
    src = _APP.read_text(encoding="utf-8")

    sha = re.search(r'^DIFFUSERS_SHA = "([0-9a-f]{40})"$', src, re.MULTILINE)
    assert sha, "DIFFUSERS_SHA must be a literal 40-hex commit SHA assigned at module scope"

    pin = re.search(
        r"diffusers @ git\+https://github\.com/huggingface/diffusers@"
        r"(?:\{DIFFUSERS_SHA\}|[0-9a-f]{40})",
        src,
    )
    assert pin, "the diffusers git install must be pinned to DIFFUSERS_SHA (or a literal 40-hex SHA)"

    assert "huggingface/diffusers@main" not in src, (
        "diffusers must never be installed from `main` — MiniMax-H3's surface is still moving, so an "
        "unpinned ref makes the image build silently non-reproducible"
    )


def test_h3_transformers_pin_is_a_literal_version() -> None:
    """D-10-DEF-4: ``transformers`` is conditioning-critical on the H3 leg, so it gets a literal pin.

    ``transformers`` owns ``Qwen3VLProcessor`` — the object that decides how many vision tokens each
    reference expands to, i.e. what the model is conditioned on. The old ``'transformers>=4.51'``
    range is what made the first metered dispatch's failure a COINCIDENCE rather than a guard: it
    resolved to a version whose replacement path raises on a pre-expanded presentation, while a 4.x
    resolution of the SAME range would have left the surplus pads un-expanded and conditioned the
    model at a plausible-but-wrong shape with nothing to catch it.

    The pre-encode no longer depends on that exception (it checks the realized expansion
    arithmetically — ``tests/test_h3_reference_geometry_agreement.py``), but a floating range on a
    conditioning-critical package is a reproducibility hole regardless: the image that TRAINS an
    adapter must be the image that RENDERS it.
    """
    src = _APP.read_text(encoding="utf-8")

    version = re.search(r'^TRANSFORMERS_VERSION = "([0-9][0-9A-Za-z.\-]*)"$', src, re.MULTILINE)
    assert version, (
        "TRANSFORMERS_VERSION must be a literal version assigned at module scope, the same "
        "single-source-of-truth shape as DIFFUSERS_SHA"
    )

    assert re.search(r"transformers==\{TRANSFORMERS_VERSION\}", src), (
        "the h3_gpu_image install must pin transformers to that constant with `==`, interpolated "
        "rather than restated (a second literal is a second thing that can drift)"
    )
    # Comments stripped first: this file DOCUMENTS the range it replaced, and an un-stripped scan
    # would fail on the explanation rather than on an actual install line.
    installs = [
        line
        for line in re.sub(r"#.*", "", src).splitlines()
        if "transformers" in line
    ]
    assert installs, "the transformers install line vanished — the scan is broken, not the image"
    assert not [line for line in installs if "transformers>=" in line], (
        f"a `transformers>=` range survives in an install line ({installs}): a range on the package "
        f"that owns Qwen3VLProcessor means the vision-token expansion the adapter was conditioned "
        f"on is decided at build time, by whatever the resolver picked that day"
    )


def test_negative_control_bare_gpu_is_flagged() -> None:
    """The real logic (not a copy of it) must still catch a ``gpu=`` with no image at all."""
    synthetic = '''
@app.function(
    gpu="A100-80GB",
    volumes={"/weights": weights_vol},
)
def forgot_the_image() -> str:
    ...
'''
    assert _offenders(synthetic) == ["forgot_the_image"]


def test_negative_control_wrong_image_family_is_flagged() -> None:
    """A ``gpu=`` paired with a NON-GPU image is just as fatal as no image — set, not "any image"."""
    synthetic = '''
@app.function(gpu="A100-80GB", image=download_image)
def cpu_image_on_a_gpu() -> str:
    ...
'''
    assert _offenders(synthetic) == ["cpu_image_on_a_gpu"]


def test_qwen_diffusers_pin_is_a_literal_40_hex_sha() -> None:
    """Family #3 supply chain: ``diffusers`` is git-installed at its OWN literal pinned SHA.

    The ``DIFFUSERS_SHA`` discipline applied a second time, and the ``@main`` ban re-asserted — but
    the load-bearing assertion here is the LAST one: ``qwen_gpu_image`` must interpolate
    ``QWEN_DIFFUSERS_SHA``, never h3's ``DIFFUSERS_SHA``. Each family pins its OWN constant, so
    bumping one family's diffusers can never silently move the other's. That property is the entire
    reason family #3 got a third image instead of widening h3's: every line-numbered Qwen citation in
    ``conditioning/qwen_edit_geometry.py`` / ``models/qwen_edit_loader.py`` /
    ``prep/qwen_edit_encode.py`` was measured against THIS SHA, and h3's was chosen for a different
    model on a different day.
    """
    src = _APP.read_text(encoding="utf-8")

    sha = re.search(r'^QWEN_DIFFUSERS_SHA = "([0-9a-f]{40})"$', src, re.MULTILINE)
    assert sha, "QWEN_DIFFUSERS_SHA must be a literal 40-hex commit SHA assigned at module scope"

    assert re.search(
        r"diffusers @ git\+https://github\.com/huggingface/diffusers@\{QWEN_DIFFUSERS_SHA\}", src
    ), (
        "the qwen_gpu_image diffusers install must interpolate QWEN_DIFFUSERS_SHA — not a second "
        "literal (which drifts) and NOT h3's DIFFUSERS_SHA (which would couple two families' "
        "reproducibility to one bump)"
    )


def test_qwen_pins_are_literal_versions_not_ranges() -> None:
    """``transformers`` and ``optimum-quanto`` are pinned EXACTLY on the qwen image, and why.

    ``transformers`` owns ``Qwen2_5_VLProcessor`` — the object that turns the control images into
    the vision tokens the model is conditioned on — so it is conditioning-critical for the same
    reason ``Qwen3VLProcessor`` is on the H3 leg, and gets the same treatment.

    ``optimum-quanto`` is pinned exactly for a sharper reason than reproducibility:
    ``models/qwen_edit_loader.quantize_qwen_edit`` is WRITTEN AGAINST a known
    ``include=``/``exclude=`` swap bug in release 0.2.4 and stays correct only by passing neither
    filter. A range could resolve past the release that reasoning describes.
    """
    src = _APP.read_text(encoding="utf-8")

    for const, pattern in (
        ("QWEN_TRANSFORMERS_VERSION", r'^QWEN_TRANSFORMERS_VERSION = "[0-9][0-9A-Za-z.\-]*"$'),
        ("QWEN_OPTIMUM_QUANTO_VERSION", r'^QWEN_OPTIMUM_QUANTO_VERSION = "[0-9][0-9A-Za-z.\-]*"$'),
    ):
        assert re.search(pattern, src, re.MULTILINE), (
            f"{const} must be a literal version assigned at module scope — the same "
            f"single-source-of-truth shape as QWEN_DIFFUSERS_SHA"
        )

    assert re.search(r"transformers==\{QWEN_TRANSFORMERS_VERSION\}", src), (
        "qwen_gpu_image must pin transformers to QWEN_TRANSFORMERS_VERSION with `==`, interpolated "
        "rather than restated"
    )
    assert re.search(r"optimum-quanto==\{QWEN_OPTIMUM_QUANTO_VERSION\}", src), (
        "qwen_gpu_image must pin optimum-quanto to QWEN_OPTIMUM_QUANTO_VERSION with `==` — the "
        "house recipe locks qfloat8 on both the transformer and the text encoder, so there is no "
        "un-quantized fallback and no version this family can be indifferent about"
    )
    installs = [
        line
        for line in re.sub(r"#.*", "", src).splitlines()
        if "optimum-quanto" in line
    ]
    assert installs, "the optimum-quanto install line vanished — the scan is broken, not the image"
    assert not [line for line in installs if "optimum-quanto>=" in line], (
        f"an `optimum-quanto>=` range survives in an install line ({installs})"
    )


def test_positive_control_qwen_image_is_accepted() -> None:
    """A GPU function declaring the Qwen family image must NOT be flagged (family #3)."""
    synthetic = '''
@app.function(
    gpu="A100-80GB",
    image=qwen_gpu_image,
    volumes={"/weights": weights_vol},
)
def qwen_stage() -> str:
    ...
'''
    assert _offenders(synthetic) == []


def test_positive_control_h3_image_is_accepted() -> None:
    """A GPU function declaring the H3 family image must NOT be flagged (H3-07)."""
    synthetic = '''
@app.function(
    gpu="A100-80GB",
    image=h3_gpu_image,
    volumes={"/weights": weights_vol},
)
def h3_stage() -> str:
    ...
'''
    assert _offenders(synthetic) == []


# --------------------------------------------------------------------------------------------------
# LTX-2.5 Stage 1 (issue #53) — ltx25_gpu_image pins + positive control.
# --------------------------------------------------------------------------------------------------


def test_positive_control_ltx25_image_is_accepted() -> None:
    """A GPU function declaring the LTX-2.5 image must NOT be flagged (issue #53 Stage 1)."""
    synthetic = '''
@app.function(
    gpu="A100-80GB",
    image=ltx25_gpu_image,
    volumes={"/weights": weights_vol},
)
def ltx25_stage() -> str:
    ...
'''
    assert _offenders(synthetic) == []


def test_ltx25_commit_sha_is_a_literal_40_hex_sha_never_main() -> None:
    """Supply-chain: ``LTX25_COMMIT_SHA`` is a literal 40-hex SHA, never ``main`` — the SAME
    D-10-PIN discipline as ``LTX2_COMMIT_SHA``, and the design's explicit "do not touch
    LTX2_COMMIT_SHA / gpu_image for this bump" guarantee (LTX25_STAGE1_DESIGN.md §11 #1)."""
    src = _APP.read_text(encoding="utf-8")

    sha = re.search(r'^LTX25_COMMIT_SHA = "([0-9a-f]{40})"$', src, re.MULTILINE)
    assert sha, "LTX25_COMMIT_SHA must be a literal 40-hex commit SHA assigned at module scope"
    # The v1.2.0 tag this design cites, verified live against the upstream clone.
    assert sha.group(1) == "d151147788a9284cca791edc6ce898007e727fe6"

    pin = re.search(
        r"git checkout (?:\{LTX25_COMMIT_SHA\}|[0-9a-f]{40})",
        src,
    )
    assert pin, "the ltx25_gpu_image checkout must be pinned to LTX25_COMMIT_SHA (or a literal SHA)"

    installs = [line for line in re.sub(r"#.*", "", src).splitlines() if "/opt/LTX-25" in line]
    assert installs, "the /opt/LTX-25 clone/checkout lines vanished — the scan is broken"
    assert not any("main" in line for line in installs), (
        "ltx25_gpu_image must never checkout `main` — the tri-family D-10-PIN discipline"
    )

    # Byte-identity guarantee #1 (LTX25_STAGE1_DESIGN.md §11): LTX2_COMMIT_SHA / gpu_image untouched.
    assert re.search(r'^LTX2_COMMIT_SHA = "d6053703e00195bc668cbd1d5eda9dc0b2e7b74a"$', src, re.MULTILINE)


def test_ltx25_transformers_pin_is_a_literal_version_in_upstream_window() -> None:
    """``transformers`` is pinned EXACTLY on ltx25_gpu_image, inside the v1.2.0 upstream window
    ``>=5.8.0,<5.15`` (LTX25_UPSTREAM_DIFF.md §B) — a static string-compare, cheap insurance
    against a future edit silently drifting the literal outside that window."""
    src = _APP.read_text(encoding="utf-8")

    version = re.search(r'^LTX25_TRANSFORMERS_VERSION = "([0-9][0-9A-Za-z.\-]*)"$', src, re.MULTILINE)
    assert version, (
        "LTX25_TRANSFORMERS_VERSION must be a literal version assigned at module scope, the same "
        "single-source-of-truth shape as TRANSFORMERS_VERSION / QWEN_TRANSFORMERS_VERSION"
    )
    parts = tuple(int(p) for p in version.group(1).split(".")[:2])
    assert (5, 8) <= parts < (5, 15), (
        f"LTX25_TRANSFORMERS_VERSION {version.group(1)!r} must parse inside the upstream window "
        f">=5.8.0,<5.15 (transformers>=5.15 breaks Gemma-4 config attribute access per the inline "
        f"upstream comment cited in LTX25_UPSTREAM_DIFF.md §B)"
    )

    assert re.search(r"transformers==\{LTX25_TRANSFORMERS_VERSION\}", src), (
        "the ltx25_gpu_image install must pin transformers to LTX25_TRANSFORMERS_VERSION with "
        "`==`, interpolated rather than restated"
    )
    installs = [
        line for line in re.sub(r"#.*", "", src).splitlines() if "transformers" in line and "LTX25" in line
    ]
    assert installs or re.search(r"transformers==\{LTX25_TRANSFORMERS_VERSION\}", src)


def test_ltx25_gpu_image_pins_one_cu129_torch_quartet_from_one_index() -> None:
    """SUPERSEDES the "shares the tri-family torch line" proof (2026-08-29, first live 2.5 run).

    That sameness was fictional: ``torch~=2.7`` resolved to torch 2.13.0+cu129 (ltx-trainer@v1.2.0's
    ``torchcodec>=0.8.1`` drags torch up) while ``unsafe-best-match`` fetched torchaudio 2.11.0+cu132
    and torchcodec 0.16.0+cu132 -> ``OSError: libcudart.so.13`` at import on the metered A100. The
    ltx25 image therefore pins the measured quartet EXPLICITLY, all ``+cu129``, from the cu129 index
    as the PRIMARY ``--index-url`` (no other index can win a wheel), BEFORE the editable installs.
    The three older images keep their shared ``torch~=`` line — asserted separately below so the
    no-confound claim still holds where it was ever true.
    """
    src = _APP.read_text(encoding="utf-8")
    start = src.index("ltx25_gpu_image = (")
    # Bound the block to THIS image's expression (its closing paren), never to a neighbouring image
    # — the older images legitimately carry the loose `torch~=` line this test forbids here.
    end = src.index("\n)\n", start)
    block = re.sub(r"#.*", "", src[start:end])

    quartet = re.findall(r"'(torch|torchvision|torchaudio|torchcodec)==([0-9][^'+]*)\+cu129'", block)
    assert {name for name, _ in quartet} == {"torch", "torchvision", "torchaudio", "torchcodec"}, (
        f"ltx25_gpu_image must pin torch, torchvision, torchaudio AND torchcodec, all +cu129 — found {quartet}"
    )
    assert "--index-url https://download.pytorch.org/whl/cu129" in block, (
        "the quartet must come from the cu129 index as the PRIMARY --index-url (not --extra-index-url), "
        "or unsafe-best-match can pick a cu132 wheel again"
    )
    assert "torch~=" not in block, "no loose torch~= pin may remain on ltx25_gpu_image (it resolved to 2.13.0)"
    # The quartet install must precede the editable ltx-core/ltx-trainer install.
    assert block.index("'torch==") < block.index("packages/ltx-core"), (
        "pin the quartet BEFORE installing ltx-core/ltx-trainer, or their floors drive the resolver"
    )

    # The three older images (defined before AND after this block) still share ONE torch line — the
    # invariant where it was ever true.
    older = src[:start] + src[end:]
    torch_lines = re.findall(r"'torch~=[^']+' '[^']+'", older)
    assert len(torch_lines) >= 2, "expected the older GPU images to carry torch~= pin lines"
    assert len(set(torch_lines)) == 1, f"older images' torch/torchvision pins diverged: {set(torch_lines)}"


def test_ltx25_gpu_image_does_not_install_ltx_pipelines() -> None:
    """Stage 1 is train-only (§9 non-goal: no sampling/rendering) — ``ltx-pipelines`` (home of
    ``ICLoraPipeline``/``TI2VidTwoStagesPipeline``) must not be installed on this image."""
    src = _APP.read_text(encoding="utf-8")
    # Isolate the ltx25_gpu_image block so a match against gpu_image's own (separately-scoped)
    # ltx-pipelines install (D-DEPTH-1's two-stage upscaler toggle) cannot leak a false pass.
    start = src.index("ltx25_gpu_image = (")
    end = src.index("\n\n", src.index("h3_gpu_image = ("))
    # Strip line comments first (this test file's OWN prose above mentions "ltx-pipelines" by
    # name, same reason every other pin-format test here strips comments before scanning).
    block = re.sub(r"#.*", "", src[start:end])
    assert "ltx-pipelines" not in block, (
        "ltx25_gpu_image must not install ltx-pipelines — Stage 1 is train-only and nothing in it "
        "imports ltx_pipelines (ICLoraPipeline/TI2VidTwoStagesPipeline are Stage-2/inference scope)"
    )
