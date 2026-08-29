"""CPU proof for the flag-gated LTX text-embedding connector at train time.

Windows-runnable, zero GPU, zero Modal, zero network. Five areas:

  1. schema   — ``training.apply_text_connector`` defaults to False, is refused off family 'ltx',
                and every shipped ``configs/*.yaml`` still loads with it False (byte identity).
  2. apply    — ``apply_text_connector`` mirrors upstream ``trainer.py:367-386``: shape preserved,
                token count preserved, LEFT padding flipped to RIGHT, legacy key handled, missing
                keys refused loudly.
  3. step     — with a stub processor the STRATEGY receives the processor's OUTPUT, not the raw
                cache; with the default ``text_connector=None`` the batch is untouched. This is the
                mutation-sensitive test: delete the call in ``training_step`` and it fails.
  4. AST      — ``training_step`` applies the connector BEFORE ``prepare_training_inputs``, and both
                LTX arms (``train`` / ``ltx25_train``) build it and thread it into ``train_loop``.
  5. loop +   — ``train_loop`` refuses a True flag with no connector (silently-ignored-knob class),
     provenance  and the run's ``provenance.json`` records the text context.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from signet_trainer.config.load import load_config, load_config_from_text
from signet_trainer.dryrun.shapes import assert_text_connector_dryrun
from signet_trainer.train.flow_match import FlowMatchingSchedule
from signet_trainer.train.run_provenance import (
    RUN_PROVENANCE_FILENAME,
    read_run_provenance,
    write_run_provenance,
)
from signet_trainer.train.step import StepDeps, training_step
from signet_trainer.train.text_connector import (
    TEXT_CONTEXT_POST,
    TEXT_CONTEXT_PRE,
    CpuStubEmbeddingsProcessor,
    apply_text_connector,
    convert_to_additive_mask,
)

_ROOT = Path(__file__).resolve().parents[1]
_CONFIGS = _ROOT / "configs"
_FNS = _ROOT / "src" / "signet_trainer" / "modal" / "fns.py"
_STEP = _ROOT / "src" / "signet_trainer" / "train" / "step.py"

#: configs/ that are NOT SignetConfig run configs (tool inputs with their own schema), so
#: ``load_config`` legitimately refuses them and they are outside the byte-identity sweep.
_NOT_RUN_CONFIGS = {"prep_textseed.yaml"}


# ==================================================================================================
# 1. schema
# ==================================================================================================


def test_the_flag_defaults_to_false_on_every_shipped_config() -> None:
    """Byte identity: nothing shipped opts in, so nothing shipped changes behaviour."""
    seen = 0
    for path in sorted(_CONFIGS.glob("*.yaml")):
        if path.name.startswith("bad_") or path.name in _NOT_RUN_CONFIGS:
            continue  # deliberately-invalid fixture, or a non-run tool config
        cfg = load_config(path)
        seen += 1
        assert cfg.training.apply_text_connector is False, (
            f"{path.name} loads with training.apply_text_connector "
            f"{cfg.training.apply_text_connector!r} — the default MUST be False so every existing "
            "config and every finished LTX run stays byte-identical (the historical pre-connector "
            "behaviour)."
        )
    assert seen > 5, f"the config sweep only found {seen} run configs — the glob is wrong."


def _yaml_with_flag(path: Path, value: bool) -> str:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data.setdefault("training", {})["apply_text_connector"] = value
    return yaml.safe_dump(data, sort_keys=False)


def test_the_flag_is_accepted_under_family_ltx() -> None:
    cfg = load_config_from_text(_yaml_with_flag(_CONFIGS / "ltx23_ic_lora.example.yaml", True))
    assert cfg.model.family == "ltx"
    assert cfg.training.apply_text_connector is True


@pytest.mark.parametrize(
    "config_name",
    ["h3_t2va_noref.example.yaml", "qwen_image_edit.example.yaml", "wan21_kaboom.example.yaml"],
)
def test_the_flag_is_refused_under_every_non_ltx_family(config_name: str) -> None:
    """Lean field-split: a knob no family reads must die at config load, not train silently."""
    path = _CONFIGS / config_name
    if not path.is_file():  # pragma: no cover — the shipped set is stable
        pytest.skip(f"{config_name} is not shipped in this tree")
    with pytest.raises(ValueError, match="apply_text_connector"):
        load_config_from_text(_yaml_with_flag(path, True))
    # …and the same config loads fine with the flag left at its default.
    assert load_config_from_text(_yaml_with_flag(path, False)).training.apply_text_connector is False


# ==================================================================================================
# 2. apply_text_connector — the mirror of upstream trainer.py:367-386
# ==================================================================================================


def _left_padded(n_text: int, n_valid: int, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A synthetic cached row: LEFT padded, exactly like the real ``conditions/*.pt``."""
    mask = torch.zeros(1, n_text, dtype=torch.int64)
    mask[:, n_text - n_valid:] = 1
    feats = (
        torch.arange(n_text, dtype=torch.float32).reshape(1, n_text, 1).expand(1, n_text, dim)
    ).contiguous()
    return feats, mask


def test_the_connector_preserves_shape_and_count_and_flips_the_padding_side() -> None:
    """The LAYOUT CONTRACT the plumbing must honour, proven against the CPU stub.

    Honest about what it is. The real reorder is UPSTREAM's ``_compute_right_pad_order``
    (embeddings_processor.py:23-38) and that code is not in this repo, so this cannot be a proof of
    it. ``CpuStubEmbeddingsProcessor`` reproduces its layout behaviour so the wiring is exercisable
    off-GPU; what is pinned here is that ``apply_text_connector`` hands the processor a
    faithfully-built additive mask and returns whatever the processor gives back, in the shape the
    strategies then consume.
    """
    feats, mask = _left_padded(8, 3, 4)
    assert int(mask[0, 0]) == 0 and int(mask[0, -1]) == 1, "the fixture must be LEFT padded"

    stub = CpuStubEmbeddingsProcessor(scale=3.0)
    out = apply_text_connector(
        {"video_prompt_embeds": feats, "prompt_attention_mask": mask}, stub.create_embeddings
    )

    assert stub.calls == 1
    assert tuple(out["video_prompt_embeds"].shape) == (1, 8, 4), (
        "the connector is dim->dim residual: shape is IDENTICAL pre and post, which is why a shape "
        "preflight can never tell the two apart."
    )
    assert int(out["prompt_attention_mask"].sum()) == 3
    assert int(out["prompt_attention_mask"][0, 0]) == 1
    assert int(out["prompt_attention_mask"][0, -1]) == 0, (
        "create_embeddings re-orders to RIGHT padding (embeddings_processor.py:23-38) — that flip "
        "IS the decisive tell between a pre- and a post-connector batch."
    )
    # The valid rows survived the permutation in order, scaled by the stub's identity connector.
    kept = out["video_prompt_embeds"][0, :3, 0]
    assert torch.allclose(kept, torch.tensor([5.0, 6.0, 7.0]) * 3.0)
    # The pad rows are zeroed by the binary mask, exactly as upstream does (`video_encoded * mask`).
    assert torch.count_nonzero(out["video_prompt_embeds"][0, 3:]) == 0


def test_the_connector_does_not_mutate_the_caller_s_dict() -> None:
    feats, mask = _left_padded(8, 3, 4)
    original = {"video_prompt_embeds": feats, "prompt_attention_mask": mask}
    out = apply_text_connector(original, CpuStubEmbeddingsProcessor().create_embeddings)
    assert original["video_prompt_embeds"] is feats, "the cached tensors must be left alone"
    assert original["prompt_attention_mask"] is mask
    assert out["video_prompt_embeds"] is not feats


def test_the_connector_carries_audio_and_the_legacy_single_tensor_shape() -> None:
    feats, mask = _left_padded(6, 2, 4)
    audio = feats * 10.0
    out = apply_text_connector(
        {"video_prompt_embeds": feats, "audio_prompt_embeds": audio, "prompt_attention_mask": mask},
        CpuStubEmbeddingsProcessor().create_embeddings,
    )
    assert "audio_prompt_embeds" in out
    assert tuple(out["audio_prompt_embeds"].shape) == (1, 6, 4)

    # Legacy format: one ``prompt_embeds`` tensor feeds BOTH modalities (trainer.py:373-377) and the
    # stale pre-connector key must not survive into the batch the strategy reads.
    legacy = apply_text_connector(
        {"prompt_embeds": feats, "prompt_attention_mask": mask},
        CpuStubEmbeddingsProcessor().create_embeddings,
    )
    assert "prompt_embeds" not in legacy
    assert "video_prompt_embeds" in legacy


def test_the_connector_batches_an_unbatched_sample() -> None:
    feats, mask = _left_padded(6, 2, 4)
    out = apply_text_connector(
        {"video_prompt_embeds": feats[0], "prompt_attention_mask": mask[0]},
        CpuStubEmbeddingsProcessor().create_embeddings,
    )
    assert out["video_prompt_embeds"].dim() == 3
    assert out["prompt_attention_mask"].dim() == 2


@pytest.mark.parametrize(
    "conditions",
    [{"prompt_attention_mask": torch.ones(1, 4, dtype=torch.int64)}, {"video_prompt_embeds": torch.zeros(1, 4, 2)}],
)
def test_the_connector_refuses_an_unrecognised_cache_shape(conditions: dict) -> None:
    with pytest.raises(KeyError):
        apply_text_connector(conditions, CpuStubEmbeddingsProcessor().create_embeddings)


def test_the_local_additive_mask_matches_upstreams_arithmetic() -> None:
    """The local mirror of ``convert_to_additive_mask`` (embeddings_processor.py:16-20)."""
    mask = torch.tensor([[0, 0, 1, 1]], dtype=torch.int64)
    additive = convert_to_additive_mask(mask, torch.float32)
    assert tuple(additive.shape) == (1, 1, 1, 4)
    assert float(additive[0, 0, 0, 2]) == 0.0
    assert float(additive[0, 0, 0, 0]) == -torch.finfo(torch.float32).max


# ==================================================================================================
# 3. step — the strategy must receive the processor's OUTPUT
# ==================================================================================================


def _identity_patchify(latent_5d: torch.Tensor) -> torch.Tensor:
    b, c, f, h, w = latent_5d.shape
    return latent_5d.reshape(b, c, f * h * w).permute(0, 2, 1).contiguous()


class _RecordingShape:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs


class _StubPatchifier:
    def patchify(self, latent_5d: torch.Tensor) -> torch.Tensor:
        return _identity_patchify(latent_5d)

    def get_patch_grid_bounds(self, output_shape, device):  # noqa: ANN001
        return torch.zeros(1)


def _make_deps(seq_len: int) -> StepDeps:
    def _get_pixel_coords(latent_coords, scale_factors, causal_fix):  # noqa: ANN001
        return torch.zeros(1, 3, seq_len, 2)

    return StepDeps(
        patchifier=_StubPatchifier(),
        get_pixel_coords=_get_pixel_coords,
        scale_factors=None,
        video_latent_shape_cls=_RecordingShape,
        modality_cls=lambda **kw: SimpleNamespace(**kw),
    )


class _CapturingModel:
    def __init__(self) -> None:
        self.seen = None

    def __call__(self, *, video, audio, perturbations):  # noqa: ANN001
        self.seen = video
        return video.latent, None


_N_TEXT, _CTX_DIM = 8, 4


def _batch() -> dict:
    feats, mask = _left_padded(_N_TEXT, 3, _CTX_DIM)
    return {
        "latent_conditions": {"latents": torch.zeros(1, 2, 1, 2, 2)},
        "text_conditions": {"video_prompt_embeds": feats, "prompt_attention_mask": mask},
    }


def _run_step(text_connector) -> _CapturingModel:  # noqa: ANN001
    model = _CapturingModel()
    training_step(
        model,
        _batch(),
        FlowMatchingSchedule(),
        np.random.default_rng(0),
        device="cpu",
        dtype=torch.float32,
        deps=_make_deps(1 * 2 * 2),
        text_connector=text_connector,
    )
    return model


def test_without_a_connector_the_strategy_sees_the_raw_cache() -> None:
    """The default path — byte-identical to every LTX run signet has trained."""
    model = _run_step(None)
    ctx = model.seen.context
    assert torch.allclose(ctx[0, :, 0], torch.arange(_N_TEXT, dtype=torch.float32)), (
        "with text_connector=None the strategy must receive the cached PRE-connector features "
        "unchanged, in their original LEFT-padded order."
    )
    # LEFT padded: the first rows are masked out (-inf), the last are valid (0.0).
    assert float(model.seen.context_mask[0, 0]) == float("-inf")
    assert float(model.seen.context_mask[0, -1]) == 0.0


def test_with_a_connector_the_strategy_sees_the_processors_output() -> None:
    """MUTATION TEST: drop the ``apply_text_connector`` call in ``training_step`` and this fails.

    The stub scales by 5.0 and right-pads, so the context reaching the model can only match if the
    connector actually ran, once, before ``prepare_training_inputs``.
    """
    stub = CpuStubEmbeddingsProcessor(scale=5.0)
    model = _run_step(stub.create_embeddings)
    assert stub.calls == 1, (
        f"the connector ran {stub.calls} times — upstream applies it exactly once per batch, "
        "before the strategy (trainer.py:367-386)."
    )
    ctx = model.seen.context
    assert torch.allclose(ctx[0, :3, 0], torch.tensor([5.0, 6.0, 7.0]) * 5.0), (
        "the strategy received the RAW cache, not the connector's output — the connector call is "
        "missing from training_step or runs after prepare_training_inputs."
    )
    # RIGHT padded now: the valid rows moved to the front, so the additive mask flipped too.
    assert float(model.seen.context_mask[0, 0]) == 0.0
    assert float(model.seen.context_mask[0, -1]) == float("-inf")


# ==================================================================================================
# 4. AST — order inside the step, and the wiring on both arms
# ==================================================================================================


def _function_def(path: Path, name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in {path}")


def test_training_step_applies_the_connector_before_prepare_training_inputs() -> None:
    fn = _function_def(_STEP, "training_step")
    apply_line = prepare_line = None
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == "apply_text_connector":
                apply_line = node.lineno
            if isinstance(func, ast.Attribute) and func.attr == "prepare_training_inputs":
                prepare_line = node.lineno
    assert apply_line is not None, (
        "training_step no longer calls apply_text_connector — the connector fix has been removed."
    )
    assert prepare_line is not None
    assert apply_line < prepare_line, (
        f"apply_text_connector is at line {apply_line}, prepare_training_inputs at {prepare_line}: "
        "upstream applies the connector BEFORE the strategy (trainer.py:367-386). Applying it after "
        "would be a no-op the strategy never sees."
    )


@pytest.mark.parametrize("arm", ["train", "ltx25_train"])
def test_both_ltx_arms_build_the_connector_and_thread_it_into_the_loop(arm: str) -> None:
    fn = _function_def(_FNS, arm)
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
    names = {n.func.id for n in calls if isinstance(n.func, ast.Name)}
    assert "build_text_connector" in names, (
        f"{arm} does not call build_text_connector — training.apply_text_connector would be a "
        "silently-ignored knob on that arm."
    )
    assert "write_run_provenance" in names, (
        f"{arm} does not write the run provenance — a sampler resolving --context auto would have "
        "nothing to read."
    )
    loop_calls = [n for n in calls if isinstance(n.func, ast.Name) and n.func.id == "train_loop"]
    assert len(loop_calls) == 1, f"{arm} calls train_loop {len(loop_calls)} times, expected 1"
    kwargs = {kw.arg for kw in loop_calls[0].keywords}
    assert "text_connector" in kwargs, (
        f"{arm} builds the connector but never threads text_connector= into train_loop."
    )


# ==================================================================================================
# 5. loop refusal + provenance
# ==================================================================================================


def _loop_config(*, apply_flag: bool) -> SimpleNamespace:
    return SimpleNamespace(
        training=SimpleNamespace(
            apply_text_connector=apply_flag,
            seed=42,
            mixed_precision="bf16",
            max_steps=1,
            gradient_accumulation_steps=1,
            max_grad_norm=1.0,
            checkpoint_every=1,
            keep_checkpoints=None,
            checkpoint_expected_minutes=None,
        ),
        conditioning=SimpleNamespace(mode="none"),
    )


def test_train_loop_refuses_a_true_flag_with_no_connector() -> None:
    """The silently-ignored-knob class (#20): a True flag that reaches no connector must not run."""
    from signet_trainer.train.loop import train_loop

    with pytest.raises(RuntimeError, match="apply_text_connector"):
        train_loop(
            model=None,
            dataset=[],
            optimizer=None,
            scheduler=None,
            schedule=None,
            ckpt_manager=None,
            config=_loop_config(apply_flag=True),
            text_connector=None,
        )


def test_train_loop_refuses_a_true_flag_under_an_injected_step_fn() -> None:
    """h3 / qwen_edit own their text path; the flag must never look honoured under their step_fn."""
    from signet_trainer.train.loop import train_loop

    with pytest.raises(RuntimeError, match="apply_text_connector"):
        train_loop(
            model=None,
            dataset=[],
            optimizer=None,
            scheduler=None,
            schedule=None,
            ckpt_manager=None,
            config=_loop_config(apply_flag=True),
            step_fn=lambda *a, **k: None,
            text_connector=object(),
        )


def test_the_run_provenance_records_the_text_context(tmp_path: Path) -> None:
    written = write_run_provenance(
        tmp_path / "run", text_context=TEXT_CONTEXT_POST, extra={"output_dir": "run"}
    )
    assert written.name == RUN_PROVENANCE_FILENAME
    record = json.loads(written.read_text(encoding="utf-8"))
    assert record["text_context"] == TEXT_CONTEXT_POST
    assert record["output_dir"] == "run"
    assert read_run_provenance(tmp_path / "run") == record

    write_run_provenance(tmp_path / "run2", text_context=TEXT_CONTEXT_PRE)
    assert read_run_provenance(tmp_path / "run2")["text_context"] == TEXT_CONTEXT_PRE

    # A run trained before this file existed reads as None — and every one of those is pre-connector.
    assert read_run_provenance(tmp_path / "never-trained") is None

    with pytest.raises(ValueError, match="text_context must be"):
        write_run_provenance(tmp_path / "run3", text_context="whatever")


# ==================================================================================================
# 6. dry-run — the flag is exercised off-GPU
# ==================================================================================================


def test_the_dryrun_exercises_the_flag_and_is_inert_at_the_default() -> None:
    off = load_config(_CONFIGS / "ltx23_ic_lora.example.yaml")
    assert assert_text_connector_dryrun(off) is None  # no-op, and no import of the connector

    on = load_config_from_text(_yaml_with_flag(_CONFIGS / "ltx23_ic_lora.example.yaml", True))
    assert_text_connector_dryrun(on)  # asserts shape / count / padding side; raises on regression


# ==================================================================================================
# 7. M1 — the connector's device (batches arrive on the CPU; the connector is on the GPU)
# ==================================================================================================


class _DeviceRecordingProcessor:
    """Records the device the features arrived on, and answers back on the CPU.

    Answering on the CPU regardless keeps the rest of the pipeline runnable on a CPU-only box while
    the INPUT device is still observed — which is the thing that was wrong.
    """

    def __init__(self) -> None:
        self.seen_device: torch.device | None = None

    def create_embeddings(self, video_features, audio_features, additive_attention_mask):  # noqa: ANN001
        self.seen_device = video_features.device
        b, s_, d_ = video_features.shape
        # Built from SHAPE, not from the incoming data: a meta tensor has no data to copy, and the
        # point of this stub is to observe the input device, not to compute anything.
        return (torch.zeros(b, s_, d_), None, torch.ones(b, s_, dtype=torch.int64))


def test_the_features_are_moved_onto_the_connectors_device_before_the_forward() -> None:
    """MUTATION TARGET: drop the ``.to(device)`` in apply_text_connector and this fails.

    signet's batches are CPU (``data/precomputed.py`` loads ``map_location="cpu"``) and the
    strategy's own ``.to(device, dtype)`` runs AFTER the connector — so without this move the very
    first step of a flag-on run puts CPU tensors into CUDA connector weights. ``meta`` stands in for
    ``cuda`` so the test runs on a CPU-only box: what matters is that the tensors are moved to the
    device the caller named, whatever it is.
    """
    feats, mask = _left_padded(8, 3, 4)
    rec = _DeviceRecordingProcessor()
    apply_text_connector(
        {"video_prompt_embeds": feats, "prompt_attention_mask": mask},
        rec.create_embeddings,
        device="meta",
    )
    assert rec.seen_device is not None
    assert rec.seen_device.type == "meta", (
        f"the connector received features on {rec.seen_device} but was told the weights live on "
        "'meta'. On Modal that is CPU features meeting CUDA connector weights -> RuntimeError on "
        "step 1 of a metered run."
    )


def test_device_None_leaves_the_tensors_where_they_are() -> None:
    """The CPU tests and the dry-run are CPU/CPU end to end; None must not move anything."""
    feats, mask = _left_padded(8, 3, 4)
    rec = _DeviceRecordingProcessor()
    apply_text_connector(
        {"video_prompt_embeds": feats, "prompt_attention_mask": mask}, rec.create_embeddings
    )
    assert rec.seen_device.type == "cpu"


def test_training_step_passes_its_device_into_the_connector() -> None:
    """AST pin: the ``device=device`` keyword on the ``apply_text_connector`` call."""
    fn = _function_def(_STEP, "training_step")
    calls = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "apply_text_connector"
    ]
    assert len(calls) == 1, f"expected 1 apply_text_connector call, found {len(calls)}"
    kw = {k.arg: k.value for k in calls[0].keywords}
    assert "device" in kw, (
        "training_step calls apply_text_connector without device= — the batch is on the CPU and the "
        "connector is on the GPU; the strategy's .to(device) runs afterwards and is too late."
    )
    assert isinstance(kw["device"], ast.Name) and kw["device"].id == "device", (
        "the device= argument must be training_step's own `device` parameter, not a literal."
    )


# ==================================================================================================
# 8. M2 — where a 2.5 SPLIT pack's text projections come from
# ==================================================================================================


_LTX25_EXAMPLE = _CONFIGS / "ltx25_train.example.yaml"
_PACKED_TE = "ltx-2.5/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"


def _split_25_yaml(**overrides) -> str:
    """The shipped 2.5 example, forced to the SPLIT layout the live 08-29 pack actually is."""
    data = yaml.safe_load(_LTX25_EXAMPLE.read_text(encoding="utf-8"))
    data.setdefault("ltx25", {})
    data["ltx25"]["checkpoint_layout"] = "split"
    data["ltx25"].setdefault("video_vae_path", "ltx-2.5/vae/ltx-2.5-video-vae-bf16.safetensors")
    for key, value in overrides.items():
        if key == "text_encoder_id":
            data["model"]["text_encoder_id"] = value
        elif key == "apply_text_connector":
            data.setdefault("training", {})["apply_text_connector"] = value
        else:
            data["ltx25"][key] = value
    return yaml.safe_dump(data, sort_keys=False)


def test_a_split_pack_with_a_gemma_directory_is_refused_at_config_load() -> None:
    """Fail-fast, off the metered container.

    ``embedding_weight_paths`` REFUSES to guess: a split transformer plus a Gemma ROOT DIRECTORY
    raises upstream (model_loader.py:107-114), because the projections live in the packed
    text-encoder file. Without this guard the flag would die at the connector build — after the 22B
    transformer load, on the A100, post-approval.
    """
    with pytest.raises(ValueError, match="text_encoder_projections_path"):
        load_config_from_text(_split_25_yaml(apply_text_connector=True))


def test_the_same_split_config_loads_fine_with_the_flag_off() -> None:
    """No false refusal: with the flag off nothing reads those weights."""
    cfg = load_config_from_text(_split_25_yaml())
    assert cfg.ltx25.checkpoint_layout == "split"
    assert cfg.training.apply_text_connector is False


@pytest.mark.parametrize(
    "overrides",
    [
        # Shape A — the live 08-29 configs: text_encoder_id IS the packed .safetensors.
        {"text_encoder_id": _PACKED_TE},
        # Shape B — the shipped example's Gemma root dir, plus the explicit projections file.
        {"text_encoder_projections_path": _PACKED_TE},
    ],
)
def test_both_supported_split_shapes_load_with_the_flag_on(overrides: dict) -> None:
    cfg = load_config_from_text(_split_25_yaml(apply_text_connector=True, **overrides))
    assert cfg.training.apply_text_connector is True


def test_a_monolith_refuses_a_projections_override() -> None:
    """A monolith carries its projections with the transformer — the knob would never be read."""
    data = yaml.safe_load(_LTX25_EXAMPLE.read_text(encoding="utf-8"))
    data.setdefault("ltx25", {})["text_encoder_projections_path"] = _PACKED_TE
    with pytest.raises(ValueError, match="text_encoder_projections_path"):
        load_config_from_text(yaml.safe_dump(data, sort_keys=False))


# --- the builder's own branch logic, against a fake ltx_trainer -----------------------------------


class _FakeProcessor:
    def __init__(self) -> None:
        object.__setattr__(self, "events", [])
        self.feature_extractor = object()

    def __setattr__(self, name, value):  # noqa: ANN001
        if name == "feature_extractor" and value is None:
            self.events.append("drop_feature_extractor")
        object.__setattr__(self, name, value)

    def to(self, device):  # noqa: ANN001
        self.events.append(f"to:{device}")
        return self

    def requires_grad_(self, flag):  # noqa: ANN001
        self.events.append(f"requires_grad_:{flag}")
        return self

    def eval(self):
        self.events.append("eval")
        return self

    def create_embeddings(self, *a, **k):  # noqa: ANN001, ANN002, ANN003
        raise AssertionError("not called in these tests")


def _install_fake_ltx_trainer(monkeypatch, *, with_gemma_arg: bool):  # noqa: ANN001
    """Inject a minimal ``ltx_trainer.model_loader`` so the builder's branching is testable on CPU."""
    import sys
    import types

    calls: dict = {"load": None, "ewp": []}
    proc = _FakeProcessor()

    if with_gemma_arg:

        def load_embeddings_processor(checkpoint_path, gemma_model_path, device="cpu", dtype=None):  # noqa: ANN001
            calls["load"] = {
                "checkpoint_path": checkpoint_path,
                "gemma_model_path": gemma_model_path,
                "device": device,
            }
            return proc

    else:

        def load_embeddings_processor(checkpoint_path, device="cpu", dtype=None):  # noqa: ANN001
            calls["load"] = {"checkpoint_path": checkpoint_path, "device": device}
            return proc

    def embedding_weight_paths(transformer_path, text_encoder_path):  # noqa: ANN001
        calls["ewp"].append((transformer_path, text_encoder_path))
        if not str(text_encoder_path).endswith(".safetensors"):
            raise ValueError(
                "is the transformer of a split checkpoint pack, whose text_embedding_projection "
                "weights live in the packed text-encoder file."
            )
        return (str(transformer_path), str(text_encoder_path))

    pkg = types.ModuleType("ltx_trainer")
    mod = types.ModuleType("ltx_trainer.model_loader")
    mod.load_embeddings_processor = load_embeddings_processor
    mod.embedding_weight_paths = embedding_weight_paths
    pkg.model_loader = mod
    monkeypatch.setitem(sys.modules, "ltx_trainer", pkg)
    monkeypatch.setitem(sys.modules, "ltx_trainer.model_loader", mod)
    return calls, proc


def test_the_builder_uses_the_explicit_pair_when_a_projections_path_is_given(monkeypatch) -> None:  # noqa: ANN001
    from signet_trainer.train.text_connector import build_text_connector

    calls, proc = _install_fake_ltx_trainer(monkeypatch, with_gemma_arg=True)
    build_text_connector(
        "/weights/ltx-2.5/transformer.safetensors",
        "/weights/gemma-4-12b-it",
        projections_path="/weights/" + _PACKED_TE,
        device="cpu",
        dtype=torch.bfloat16,
    )
    assert calls["ewp"] == [], (
        "embedding_weight_paths must NOT be consulted when the packed file is named explicitly — it "
        "raises for a split transformer + Gemma directory."
    )
    assert calls["load"]["checkpoint_path"] == (
        "/weights/ltx-2.5/transformer.safetensors",
        "/weights/" + _PACKED_TE,
    )
    assert calls["load"]["gemma_model_path"] == "/weights/gemma-4-12b-it", (
        "gemma_model_path keeps its upstream meaning — the encoder config read, not the weights."
    )
    assert calls["load"]["device"] == "cpu", "the processor must be BUILT on CPU (run-6 OOM)"
    # SHOULD: the extractor is dropped BEFORE the move, so it never transits the GPU next to the 22B.
    assert proc.events.index("drop_feature_extractor") < proc.events.index("to:cpu"), (
        f"feature_extractor must be dropped before .to(device); got {proc.events}"
    )
    assert "requires_grad_:False" in proc.events


def test_the_builder_derives_the_pair_when_the_encoder_id_is_already_the_packed_file(  # noqa: E501
    monkeypatch,  # noqa: ANN001
) -> None:
    from signet_trainer.train.text_connector import build_text_connector

    packed = "/weights/" + _PACKED_TE
    calls, _proc = _install_fake_ltx_trainer(monkeypatch, with_gemma_arg=True)
    build_text_connector("/weights/t.safetensors", packed, device="cpu")
    assert calls["ewp"] == [("/weights/t.safetensors", packed)]
    assert calls["load"]["checkpoint_path"] == ("/weights/t.safetensors", packed)


def test_the_builder_uses_the_2_3_pins_three_argument_signature(monkeypatch) -> None:  # noqa: ANN001
    """d6053703's load_embeddings_processor has no gemma_model_path — inspected, not assumed."""
    from signet_trainer.train.text_connector import build_text_connector

    calls, _proc = _install_fake_ltx_trainer(monkeypatch, with_gemma_arg=False)
    build_text_connector("/weights/ltx23-22b.safetensors", "/weights/gemma", device="cpu")
    assert calls["ewp"] == []
    assert calls["load"]["checkpoint_path"] == "/weights/ltx23-22b.safetensors"
    assert "gemma_model_path" not in calls["load"]


# ==================================================================================================
# 9. SHOULD — the flag decides the recorded context, not just the write site
# ==================================================================================================


@pytest.mark.parametrize("arm", ["train", "ltx25_train"])
def test_the_post_connector_marker_is_set_inside_the_flag_branch(arm: str) -> None:
    """AST pin: ``_text_context = TEXT_CONTEXT_POST`` lives under ``if ...apply_text_connector:``.

    Without this a run could write "post-connector" provenance while the flag was off (or the
    reverse), and the sampler's --context auto would be confidently wrong.
    """
    fn = _function_def(_FNS, arm)
    branches = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.If)
        and isinstance(n.test, ast.Attribute)
        and n.test.attr == "apply_text_connector"
    ]
    assert len(branches) == 1, (
        f"{arm}: expected 1 apply_text_connector branch, found {len(branches)}"
    )
    branch = branches[0]

    def _assigns_post(body) -> bool:  # noqa: ANN001
        return any(
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_text_context" for t in node.targets)
            and isinstance(node.value, ast.Name)
            and node.value.id == "TEXT_CONTEXT_POST"
            for stmt in body
            for node in ast.walk(stmt)
        )

    assert _assigns_post(branch.body), (
        f"{arm}: the TRUE branch of `if config.training.apply_text_connector:` does not set "
        "_text_context = TEXT_CONTEXT_POST — the provenance would not track the flag."
    )
    assert not _assigns_post(branch.orelse), (
        f"{arm}: the ELSE branch sets TEXT_CONTEXT_POST — a flag-off run would claim it applied the "
        "connector."
    )
