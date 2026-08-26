"""The extracted preprocess stage is EXECUTED, so the seam parameters are proved used, not present.

Every other test of the extraction reads source. Source scans prove a parameter exists; they cannot
prove the body reaches for it. That gap is exactly where a threading bug hides — a ``roots`` field
composed into a path nobody loads, a ``commit`` callback accepted and never called, an ``open_image``
that the body politely ignores in favour of something it kept — and on the Modal path every one of
those surfaces only after ~40 GiB of weights are resident.

So this drives ``run_qwen_edit_preprocess`` end to end on the CPU with stub loaders (the
``tests/test_qwen_edit_prep.py`` fixture style: tiny synthetic images, a stub Qwen2.5-VL, a stub
VAE) and records what each injected callable was handed. **Zero GPU, zero Modal, zero weights, zero
network.** The pure pieces — the geometry, the slot resolver, the cache key, ``prepare_qwen_edit_
image`` — run for REAL, because stubbing them would be stubbing the thing under test.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from signet_trainer.stages.qwen_edit import QwenEditRoots, run_qwen_edit_preprocess

_STAGE = "signet_trainer.stages.qwen_edit"
_LOADER = "signet_trainer.models.qwen_edit_loader"
_ENCODE = "signet_trainer.prep.qwen_edit_encode"


class _Recorder:
    """One place every stub reports to, so ORDER is assertable and not just membership."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def note(self, what: str, payload: Any = None) -> None:
        self.calls.append((what, payload))

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]

    def payload(self, what: str) -> Any:
        matches = [p for name, p in self.calls if name == what]
        assert len(matches) == 1, f"expected exactly one {what!r} call, got {len(matches)}"
        return matches[0]


@pytest.fixture
def corpus(tmp_path: Path) -> dict[str, Any]:
    """A one-sample corpus: a manifest parent, one control dir, one control file on disk."""
    from PIL import Image

    data_root = tmp_path / "data"
    (data_root / "input").mkdir(parents=True)
    Image.new("RGB", (64, 64), (200, 120, 40)).save(data_root / "input" / "s1.png")
    return {
        "metadata_path": str(data_root / "metadata.jsonl"),
        "data_root": data_root,
        "roots": QwenEditRoots(
            weights=tmp_path / "weights",
            dataset=tmp_path / "dataset",
            checkpoints=tmp_path / "checkpoints",
        ),
    }


@pytest.fixture
def stubs(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    """Replace every call that would need real weights; leave every pure call alone."""
    from PIL import Image

    rec = _Recorder()

    def _arch_gate(checkpoint_path: str, **kwargs: Any) -> tuple[str, None]:
        rec.note("arch_gate", {"checkpoint_path": checkpoint_path, **kwargs})
        return "stub gate line", None

    def _load_processor(processor_path: str, **_: Any) -> object:
        rec.note("load_processor", processor_path)
        return object()

    def _load_text_encoder(path: str, **kwargs: Any) -> object:
        rec.note("load_text_encoder", {"path": path, **kwargs})
        return object()

    def _load_vae(path: str, **kwargs: Any) -> object:
        rec.note("load_vae", {"path": path, **kwargs})
        return object()

    monkeypatch.setattr(f"{_STAGE}.run_qwen_edit_arch_gate", _arch_gate)
    monkeypatch.setattr(f"{_STAGE}._qwen_edit_load_processor", _load_processor)
    monkeypatch.setattr(f"{_LOADER}.load_qwen_edit_text_encoder", _load_text_encoder)
    monkeypatch.setattr(f"{_LOADER}.load_qwen_edit_vae", _load_vae)
    monkeypatch.setattr(
        f"{_LOADER}.assert_qwen_edit_text_encoder_vision",
        lambda *a, **k: "stub vision census",
    )
    monkeypatch.setattr(f"{_LOADER}.quantize_qwen_edit", lambda *a, **k: None)

    monkeypatch.setattr(
        f"{_ENCODE}.encode_qwen_edit_text_conditions",
        lambda *a, **k: {"stub": "text", "cache_key": k.get("cache_key")},
    )
    monkeypatch.setattr(f"{_ENCODE}.encode_qwen_edit_target_latents", lambda *a, **k: {"stub": "tgt"})
    monkeypatch.setattr(f"{_ENCODE}.encode_qwen_edit_control_latents", lambda *a, **k: {"stub": "ctl"})
    monkeypatch.setattr(f"{_ENCODE}.qwen_edit_vae_latent_stats", lambda vae: (0.0, 1.0))
    monkeypatch.setattr(
        f"{_ENCODE}.free_qwen_edit_text_encoder",
        lambda *a, **k: rec.note("free_text_encoder"),
    )

    def _write(output_root: Any, rel: Any, **payloads: Any) -> None:
        rec.note("write", {"output_root": Path(str(output_root)), "rel": rel, "keys": sorted(payloads)})

    def _cache_complete(output_root: Any, rels: Any) -> str:
        rec.note("cache_complete", {"output_root": Path(str(output_root)), "rels": list(rels)})
        return "1 sample(s) x 3 source(s)"

    monkeypatch.setattr(f"{_ENCODE}.write_qwen_edit_precomputed", _write)
    monkeypatch.setattr(f"{_ENCODE}.assert_qwen_edit_cache_complete", _cache_complete)

    # NOT stubbed, on purpose: ``prepare_qwen_edit_image``, ``resolve_qwen_edit_control_sources``,
    # ``qwen_edit_control_identity``, ``qwen_edit_text_cache_key`` and the geometry helpers all run
    # for real on the tiny images below. They are the encode decisions the stage orchestrates;
    # stubbing them would leave the test asserting against its own mocks.
    assert Image is not None
    return rec


def _run(
    corpus: dict[str, Any], stubs: _Recorder, monkeypatch: pytest.MonkeyPatch,
    **overrides: Any,
) -> str:
    from PIL import Image

    def _manifest_rows(metadata_path: str, **kwargs: Any) -> list[dict]:
        stubs.note("manifest_rows", {"metadata_path": metadata_path, **kwargs})
        return [{"media_path": "frames/s1.png", "caption": "a shepherd, painted"}]

    def _open_image(path: Any) -> Any:
        stubs.note("open_image", str(path))
        return Image.new("RGB", (64, 64), (10, 20, 30))

    def _qwen_output_rel(media_path: str) -> Any:
        stubs.note("qwen_output_rel", media_path)
        return Path("frames/s1")

    def _commit() -> None:
        stubs.note("commit")

    kwargs: dict[str, Any] = {
        "roots": corpus["roots"],
        "metadata_path": corpus["metadata_path"],
        "output_dir": str(corpus["roots"].dataset / "precomputed_r1"),
        "control_dirs": ("input",),
        "control_slots": 1,
        "blank_slots": (),
        "blank_slot_fill": "white",
        "control_area_px": 1024 * 1024,
        "condition_area_px": 384 * 384,
        "control_cache_key_mode": "content",
        "cache_text_embeddings": False,
        "text_embed_dim": 3584,
        "target_width": 1024,
        "target_height": 1024,
        "model_id": "qwen-image-edit-2511/transformer",
        "vae_id": "qwen-image-edit-2511/vae",
        "text_encoder_id": "qwen-image-edit-2511/text_encoder",
        "pipeline_root_id": "qwen-image-edit-2511",
        "commit": _commit,
    }
    kwargs.update(overrides)
    # The three manifest helpers are MODULE-LEVEL imports in the stage now, not parameters, so they
    # are bound over rather than passed. Same proof either way: what the body reaches for is what
    # gets recorded, and a body that stopped reaching for one of them fails the assertions below.
    monkeypatch.setattr(f"{_STAGE}._h3_manifest_rows", _manifest_rows)
    monkeypatch.setattr(f"{_STAGE}._h3_open_reference_image", _open_image)
    monkeypatch.setattr(f"{_STAGE}._qwen_edit_output_rel", _qwen_output_rel)
    return run_qwen_edit_preprocess(**kwargs)


def test_the_stage_runs_end_to_end_and_reaches_every_injected_callable(
    corpus: dict[str, Any], stubs: _Recorder, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The four injected callables are USED, in the stage's documented order, exactly once each."""
    summary = _run(corpus, stubs, monkeypatch)

    names = stubs.names()
    assert names.count("manifest_rows") == 1, "the manifest walk must go through the injected reader"
    assert names.count("qwen_output_rel") == 1, "one rel per sample, from the injected deriver"
    assert names.count("commit") == 1, "commit-or-vanish is one call, at the end"
    assert stubs.payload("manifest_rows")["metadata_path"] == corpus["metadata_path"]

    # The strict body order the docstring pins: gate -> PHASE A -> free -> PHASE B -> guard -> commit.
    ordered = [n for n in names if n in {"arch_gate", "free_text_encoder", "load_vae", "cache_complete", "commit"}]
    assert ordered == ["arch_gate", "free_text_encoder", "load_vae", "cache_complete", "commit"], (
        f"the stage's order changed: {ordered}. The gate is first and unconditional, the VAE loads "
        f"only after the encoder is freed (they must never coexist), and the completeness guard "
        f"runs before the commit."
    )
    assert "precomputed_r1" in summary


def test_every_component_path_is_composed_from_roots_weights(
    corpus: dict[str, Any], stubs: _Recorder, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``roots.weights`` is what ``WEIGHTS_DIR`` was: each component is addressed under it."""
    _run(corpus, stubs, monkeypatch)
    weights = corpus["roots"].weights

    assert stubs.payload("arch_gate")["checkpoint_path"] == str(
        weights / "qwen-image-edit-2511/transformer"
    )
    assert stubs.payload("load_processor") == str(weights / "qwen-image-edit-2511" / "processor"), (
        "the PROCESSOR comes from the pipeline root's processor/ subfolder — the measured failure "
        "the body's own comment records, and it must survive the move"
    )
    assert stubs.payload("load_text_encoder")["path"] == str(
        weights / "qwen-image-edit-2511/text_encoder"
    )
    assert stubs.payload("load_vae")["path"] == str(weights / "qwen-image-edit-2511/vae")
    assert stubs.payload("arch_gate")["config_source"] == str(weights / "qwen-image-edit-2511")


def test_the_cache_is_written_under_the_output_dir_at_the_injected_rel(
    corpus: dict[str, Any], stubs: _Recorder, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``output_dir`` and the injected ``qwen_output_rel`` decide where every payload lands."""
    _run(corpus, stubs, monkeypatch)
    output_root = corpus["roots"].dataset / "precomputed_r1"
    writes = [p for name, p in stubs.calls if name == "write"]
    assert len(writes) == 2, "one text payload (PHASE A) + one target/control payload (PHASE B)"
    assert {str(w["rel"]) for w in writes} == {str(Path("frames/s1"))}
    assert {w["output_root"] for w in writes} == {output_root}
    assert stubs.payload("cache_complete")["output_root"] == output_root
    assert stubs.payload("cache_complete")["rels"] == [str(Path("frames/s1"))]


def test_open_image_is_the_only_route_to_a_source_file(
    corpus: dict[str, Any], stubs: _Recorder, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both channels open their sources through the INJECTED reader, control dirs manifest-relative.

    The same control image is prepared TWICE, from the source, at two different budgets — the trap
    the body's own banner names. Three opens for one sample: the control at the VL budget, the
    target, and the control again at the VAE budget.
    """
    _run(corpus, stubs, monkeypatch)
    opened = [p for name, p in stubs.calls if name == "open_image"]
    control = str(corpus["data_root"] / "input" / "s1.png")
    target = str(corpus["data_root"] / "frames/s1.png")
    assert opened.count(control) == 2, (
        f"the control must be opened once per budget, from the SOURCE; got {opened}"
    )
    assert target in opened, (
        "control_dirs are resolved against the manifest's parent, and so is media_path — a bare "
        "relative path must never resolve against the process CWD"
    )


def test_gate_device_is_threaded_and_defaults_to_the_modal_value(
    corpus: dict[str, Any], stubs: _Recorder, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default ``"cuda"`` = the Modal call; ``"cpu"`` reaches the gate and nothing else.

    This is the parameter that keeps a shared card usable: the arch gate runs NO forward pass, so
    loading it to the host costs nothing but RAM. If it were accepted and ignored, ``--gate-on-cpu``
    would be a flag that quietly did nothing on a card that then OOMs.
    """
    _run(corpus, stubs, monkeypatch)
    assert stubs.payload("arch_gate")["device"] == "cuda"
    assert stubs.payload("arch_gate")["release"] is True, (
        "release=True is what frees the transformer before the Qwen2.5-VL encoder loads; the two "
        "must never coexist"
    )

    stubs.calls.clear()
    _run(corpus, stubs, monkeypatch, gate_device="cpu")
    assert stubs.payload("arch_gate")["device"] == "cpu"
    assert stubs.payload("load_text_encoder")["device"] == "cuda", (
        "only the GATE moves: PHASE A's encoder placement is the stage's own and is not a knob"
    )


def test_a_missing_seam_parameter_is_a_typeerror_before_anything_loads(
    corpus: dict[str, Any], stubs: _Recorder, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ``fns.py`` contract survives the move: a threading gap raises at the call, not inside.

    "With no defaults a threading gap is a ``TypeError`` at dispatch, before a container is even
    allocated, instead of a silent wrong default inside a paid one."
    """
    with pytest.raises(TypeError, match="metadata_path"):
        run_qwen_edit_preprocess(  # ``metadata_path`` omitted — the whole point
            roots=corpus["roots"],
            output_dir="unused",
            control_dirs=(),
            control_slots=0,
            blank_slots=(),
            blank_slot_fill="white",
            control_area_px=1,
            condition_area_px=1,
            control_cache_key_mode="content",
            cache_text_embeddings=False,
            text_embed_dim=3584,
            target_width=64,
            target_height=64,
            model_id="m",
            vae_id="v",
            text_encoder_id="t",
            pipeline_root_id="p",
        )
    assert not stubs.names(), "nothing may load before the signature is satisfied"
