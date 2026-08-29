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
