"""CPU proof for LTX-2.5 Stage 1.5 — ORDERED multi-reference (IC-LoRA) conditioning.

Windows-runnable, zero GPU, zero Modal, zero network. Seven areas, in the order the feature is
crossed by a real run:

  1. schema      — the slot surface and every refusal it owes (upstream role columns, the 2.3
                   reverse guard, the legacy-field split, the downscale knob, the frame law), plus
                   the byte-identity claim: every shipped ``configs/*.yaml`` still loads.
  2. strategy    — N == 1 is TENSOR-EQUAL to the pre-change ``ICLoraStrategy`` (the algorithm is
                   transcribed here as an oracle, so this is an equality proof and not a
                   self-comparison), and N == 2/3 sum correctly on every axis.
  3. encode      — ``encode_reference_slots`` with a recording stub: the exact upstream kwargs per
                   slot (``main_media_column`` above all), the by-index output dirs, and the count
                   refusal.
  4. provenance  — the key is omitted when None, recorded when set, and compared on both gates.
  5. entrypoint  — AST: the refusal set shrank to inpaint/audio_to_video and the slot list is
                   threaded into the spawn.
  6. dryrun      — Sigma pricing, and the legacy path unchanged.
  7. retry       — the two 2.5 arms and the generation axis (issue #85).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from signet_trainer.conditioning.ic_lora import ICLoraStrategy
from signet_trainer.conditioning.strategy import (
    MAX_REFERENCE_SLOTS,
    REFERENCE_BATCH_KEYS,
    REFERENCE_LATENT_DIRS,
    compute_seq_len,
)
from signet_trainer.config.load import load_config
from signet_trainer.config.schema import ConditioningConfig, ReferenceSlot
from signet_trainer.config.validators import UPSTREAM_DATASET_ROLE_COLUMNS
from signet_trainer.data.cache_provenance import (
    assert_cache_provenance,
    assert_output_dir_ready_for_ltx25_encode,
    read_provenance,
    write_provenance,
)
from signet_trainer.dryrun.shapes import (
    assert_reference_slot_latents,
    build_dryrun_inputs,
    ic_lora_reference_seq_len,
)
from signet_trainer.modal.retry_policy import ARM_MAX_RETRIES, resolve_arm
from signet_trainer.prep.ltx25_reference_encode import (
    encode_reference_slots,
    reference_slot_records,
    slot_latents_dir,
)
from signet_trainer.train.flow_match import FlowMatchingSchedule
from signet_trainer.train.loop import build_conditioning_kwargs, reference_sources_for
from signet_trainer.train.step import StepDeps

_ROOT = Path(__file__).resolve().parents[1]
_CONFIGS = _ROOT / "configs"
_MULTIREF_YAML = _CONFIGS / "ltx25_ic_lora_multiref.example.yaml"
_MULTIREF_SEQ_YAML = _CONFIGS / "ltx25_ic_lora_multiref_seq.example.yaml"

#: configs/ that are NOT SignetConfig run configs (tool inputs with their own schema), so
#: ``load_config`` legitimately refuses them and they are outside the byte-identity sweep.
_NOT_RUN_CONFIGS = {"prep_textseed.yaml"}


# ==================================================================================================
# 0. shared CPU stubs (same shape as tests/test_ic_lora_strategy.py's, widened to N reference calls)
# ==================================================================================================


def _identity_patchify(latent_5d: torch.Tensor) -> torch.Tensor:
    b, c, f, h, w = latent_5d.shape
    return latent_5d.reshape(b, c, f * h * w).permute(0, 2, 1).contiguous()


class _RecordingShape:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.seq = kwargs["frames"] * kwargs["height"] * kwargs["width"]


class _StubPatchifier:
    def patchify(self, latent_5d: torch.Tensor) -> torch.Tensor:
        return _identity_patchify(latent_5d)

    def get_patch_grid_bounds(self, output_shape, device):  # noqa: ANN001
        return output_shape


def _make_deps(*, pos_fill: float = 1.0) -> StepDeps:
    def _get_pixel_coords(latent_coords, scale_factors, causal_fix):  # noqa: ANN001
        return torch.full((1, 3, latent_coords.seq, 2), float(pos_fill))

    return StepDeps(
        patchifier=_StubPatchifier(),
        get_pixel_coords=_get_pixel_coords,
        scale_factors=None,
        video_latent_shape_cls=_RecordingShape,
        modality_cls=lambda **kw: SimpleNamespace(**kw),
    )


class _FixedSchedule:
    def __init__(self, sigma: float) -> None:
        self.sigma = sigma

    def sample_timesteps(self, batch_size, seq_len, rng):  # noqa: ANN001
        return np.full(batch_size, self.sigma, dtype=np.float64)


def _sample(target: torch.Tensor, refs: list[torch.Tensor], *, n_text: int = 4, ctx: int = 8):
    batch = {
        "latent_conditions": {"latents": target},
        "text_conditions": {
            "video_prompt_embeds": torch.randn(n_text, ctx),
            "prompt_attention_mask": torch.ones(n_text, dtype=torch.long),
        },
        "idx": 0,
    }
    for i, ref in enumerate(refs):
        batch[REFERENCE_BATCH_KEYS[i]] = {"latents": ref}
    return batch


def _make_ic(*, sources=None, downscale: int = 1, deps=None, sigma: float = 0.5) -> ICLoraStrategy:
    kwargs = {} if sources is None else {"reference_sources": sources}
    return ICLoraStrategy(
        deps=deps if deps is not None else _make_deps(),
        schedule=_FixedSchedule(sigma),
        first_frame_conditioning_p=0.0,
        reference_downscale_factor=downscale,
        device="cpu",
        dtype=torch.float32,
        **kwargs,
    )


# ==================================================================================================
# 1. schema
# ==================================================================================================


def _cfg_text(*, slots: str, generation: str = '"2.5"', dims: str = "[1344, 768, 1]",
              buckets: str = "1344x768x1", extra_conditioning: str = "") -> str:
    return f"""
training_dims: {dims}
model:
  model_id: ltx-2.5-22b-dev.safetensors
  text_encoder_id: gemma-4-12b-it
  ltx_generation: {generation}
data:
  preprocessed_data_root: /dataset/.precomputed_ltx25_multiref
  batch_size: 1
  resolution_buckets:
    - {buckets}
training:
  max_steps: 10
conditioning:
  mode: ic_lora
  conditioning_source: paired
{extra_conditioning}  references:
{slots}
output_dir: outputs/x
"""


def _load_text(tmp_path: Path, text: str):
    path = tmp_path / "cfg.yaml"
    path.write_text(text, encoding="utf-8")
    return load_config(path)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_one_two_and_three_slots_load(tmp_path: Path, n: int) -> None:
    slots = "".join(f"    - column: ref_{i + 1}\n      frames: 1\n" for i in range(n))
    cfg = _load_text(tmp_path, _cfg_text(slots=slots))
    assert [s.column for s in cfg.conditioning.references] == [f"ref_{i + 1}" for i in range(n)]
    assert all(s.frames == 1 for s in cfg.conditioning.references)


def test_four_slots_are_refused() -> None:
    with pytest.raises(ValueError, match=f"1..{MAX_REFERENCE_SLOTS}"):
        ConditioningConfig(
            mode="ic_lora",
            references=[{"column": f"ref_{i}"} for i in range(1, 5)],
        )


def test_zero_slots_are_refused() -> None:
    """An EMPTY list is not "no references": it is a slot block that reaches no strategy."""
    with pytest.raises(ValueError, match=f"1..{MAX_REFERENCE_SLOTS}"):
        ConditioningConfig(mode="ic_lora", references=[])


def test_duplicate_slot_columns_are_refused() -> None:
    with pytest.raises(ValueError, match="duplicate column"):
        ConditioningConfig(
            mode="ic_lora",
            references=[{"column": "ref_1"}, {"column": "ref_1"}],
        )


@pytest.mark.parametrize("role_column", sorted(UPSTREAM_DATASET_ROLE_COLUMNS))
def test_every_upstream_role_or_alias_column_is_refused(role_column: str) -> None:
    """No slot may ride upstream's convention-based detection -- the literal is transcribed from
    ``process_dataset.py:51-52`` at v1.2.0, and EVERY name in it is refused, not just the obvious
    ``reference_video``."""
    with pytest.raises(ValueError, match="process_dataset.py:51-52"):
        ConditioningConfig(mode="ic_lora", references=[{"column": role_column}])


def test_the_role_literal_matches_upstream_exactly() -> None:
    """The set is a TRANSCRIPTION, so pin its contents -- a drift here silently re-opens the
    double-encode/silent-ignore hole the refusal closes."""
    assert UPSTREAM_DATASET_ROLE_COLUMNS == {
        # _KNOWN_ROLES
        "video",
        "audio",
        "reference_video",
        "reference_audio",
        "video_mask",
        "audio_mask",
        "caption",
        # _LEGACY_ALIASES keys
        "media_path",
        "ref_media_path",
    }


def test_references_under_a_non_ic_lora_mode_are_refused() -> None:
    with pytest.raises(ValueError, match="only by the IC-LoRA strategy|mode is 'none'"):
        ConditioningConfig(mode="none", references=[{"column": "ref_1"}])


def test_references_on_the_2_3_arm_are_refused(tmp_path: Path) -> None:
    """The reverse guard: the 2.3 arms read a single reference_column and would silently train one
    slot, ignoring the rest."""
    with pytest.raises(ValueError, match="ltx_generation"):
        _load_text(
            tmp_path,
            _cfg_text(slots="    - column: ref_1\n", generation='"2.3"'),
        )


def test_ic_lora_on_the_2_5_arm_without_slots_is_refused(tmp_path: Path) -> None:
    """The 2.5 preprocess arm has NO reference_column path (upstream removed the kwarg at v1.2.0),
    so a slot-less ic_lora run would encode zero reference latents and then fail at train time on a
    missing dir -- or pair zero samples. It dies at config load instead."""
    text = _cfg_text(slots="    - column: ref_1").split("  references:")[0]
    text += "output_dir: outputs/x"
    path = tmp_path / "noslots.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="conditioning.references is unset"):
        load_config(path)


def test_ic_lora_on_the_2_3_arm_without_slots_still_loads() -> None:
    """...and the 2.3 single-reference surface is untouched by that guard."""
    cfg = load_config(_CONFIGS / "ltx23_ic_lora.example.yaml")
    assert cfg.conditioning.mode == "ic_lora"
    assert cfg.conditioning.references is None


def test_legacy_reference_fields_alongside_references_are_refused() -> None:
    with pytest.raises(ValueError, match="legacy single-reference field"):
        ConditioningConfig(
            mode="ic_lora",
            reference_column="my_refs",
            references=[{"column": "ref_1"}],
        )


def test_non_default_downscale_factor_with_references_is_refused() -> None:
    with pytest.raises(ValueError, match="reference_downscale_factor"):
        ConditioningConfig(
            mode="ic_lora",
            reference_downscale_factor=2,
            references=[{"column": "ref_1"}],
        )


def test_slot_frames_must_obey_the_ltx_frame_law() -> None:
    with pytest.raises(ValueError, match="invalid frame count"):
        ReferenceSlot(column="ref_1", frames=5)


def test_slot_frames_between_one_and_the_target_are_refused(tmp_path: Path) -> None:
    """SHOULD-15: signet applies no temporal offset between prefixes, so only 1 or the target F is
    honestly supported."""
    with pytest.raises(ValueError, match="neither 1 nor the target frame count"):
        _load_text(
            tmp_path,
            _cfg_text(
                slots="    - column: ref_1\n      frames: 9\n",
                dims="[1344, 768, 25]",
                buckets="1344x768x25",
            ),
        )


def test_slot_frames_equal_to_the_target_are_accepted(tmp_path: Path) -> None:
    cfg = _load_text(
        tmp_path,
        _cfg_text(
            slots="    - column: ref_1\n      frames: 25\n",
            dims="[1344, 768, 25]",
            buckets="1344x768x25",
        ),
    )
    assert cfg.conditioning.references[0].frames == 25


def test_every_shipped_config_still_loads() -> None:
    """BYTE-IDENTITY. ``references`` defaults to None, so no shipped config's meaning changed --
    and none of them may have been broken by the new guards either."""
    shipped = sorted(_CONFIGS.glob("*.yaml"))
    assert len(shipped) >= 20, "the configs dir did not resolve"
    broken = []
    for path in shipped:
        if path.name.startswith("bad_") or path.name in _NOT_RUN_CONFIGS:
            continue  # deliberately-invalid fixture, or a non-run tool config
        try:
            cfg = load_config(path)
        except Exception as exc:  # noqa: BLE001 -- the point is to report, not to raise
            broken.append(f"{path.name}: {exc}")
            continue
        if path not in (_MULTIREF_YAML, _MULTIREF_SEQ_YAML):
            assert cfg.conditioning.references is None, (
                f"{path.name} gained a reference slot list it never declared"
            )
    assert not broken, broken


def test_the_two_new_examples_declare_what_the_plan_specified() -> None:
    two = load_config(_MULTIREF_YAML)
    assert [s.column for s in two.conditioning.references] == ["ref_1", "ref_2"]
    assert all(s.frames == 1 for s in two.conditioning.references)
    assert two.training_dims == (1344, 768, 1)
    assert two.data.strict_precomputed_pairing is True
    assert two.conditioning.reference_downscale_factor == 1
    assert two.conditioning.conditioning_source == "paired"
    assert two.model.ltx_generation == "2.5"
    assert two.validation.in_loop_sampling is False

    three = load_config(_MULTIREF_SEQ_YAML)
    assert [s.column for s in three.conditioning.references] == ["ref_1", "ref_2", "ref_3"]
    assert three.training_dims == (1344, 768, 25)
    assert three.data.strict_precomputed_pairing is True


# ==================================================================================================
# 2. strategy
# ==================================================================================================


def _legacy_prepare(strat: ICLoraStrategy, batch, rng):
    """The PRE-CHANGE ``ICLoraStrategy.prepare_training_inputs``, transcribed verbatim.

    This is the oracle for the N == 1 equality claim. Comparing the new implementation against
    itself would prove nothing; comparing it against the algorithm it replaced is the actual
    guarantee -- that every 2.3 IC-LoRA run keeps producing the same tensors.
    """
    deps, device, dtype = strat.deps, strat.device, strat.dtype
    latent_conditions = batch["latent_conditions"]
    ref_latent_conditions = batch["ref_latent_conditions"]
    text_conditions = batch["text_conditions"]

    target_latent = strat._unwrap_latent(latent_conditions["latents"])
    ref_latent = strat._unwrap_latent(ref_latent_conditions["latents"])
    batch_size, _c, tgt_f, tgt_h, tgt_w = target_latent.shape
    _rb, _rc, ref_f, ref_h, ref_w = ref_latent.shape
    fps = float(latent_conditions.get("fps", strat.fps) or strat.fps)

    target_patched = deps.patchifier.patchify(target_latent)
    ref_patched = deps.patchifier.patchify(ref_latent)
    target_seq_len = target_patched.shape[1]
    ref_seq_len = ref_patched.shape[1]

    noise_patched = torch.randn_like(target_patched)
    t_np = strat.schedule.sample_timesteps(batch_size, target_seq_len, rng)
    sigmas = torch.tensor(t_np, device=device, dtype=dtype)

    sigmas_expanded = sigmas.view(-1, 1, 1)
    noisy_target = (1 - sigmas_expanded) * target_patched + sigmas_expanded * noise_patched
    video_target = noise_patched - target_patched

    target_timesteps = sigmas.view(-1, 1).expand(-1, target_seq_len)
    target_cond_mask = torch.zeros(batch_size, target_seq_len, dtype=torch.bool, device=device)
    noisy_target = torch.where(target_cond_mask.unsqueeze(-1), target_patched, noisy_target)
    target_timesteps = torch.where(
        target_cond_mask, torch.zeros_like(target_timesteps), target_timesteps
    )
    ref_timesteps = torch.zeros(batch_size, ref_seq_len, dtype=dtype, device=device)

    combined_latents = torch.cat([ref_patched, noisy_target], dim=1)
    combined_timesteps = torch.cat([ref_timesteps, target_timesteps], dim=1)

    ref_positions = strat._build_video_positions(
        frames=ref_f, height=ref_h, width=ref_w, batch_size=batch_size, fps=fps
    )
    target_positions = strat._build_video_positions(
        frames=tgt_f, height=tgt_h, width=tgt_w, batch_size=batch_size, fps=fps
    )
    positions = torch.cat([ref_positions, target_positions], dim=2)

    embeds = text_conditions["video_prompt_embeds"].to(device, dtype=dtype)
    mask = text_conditions["prompt_attention_mask"].to(device)
    if embeds.dim() == 2:
        embeds = embeds.unsqueeze(0)
    if mask.dim() == 1:
        mask = mask.unsqueeze(0)
    additive = torch.zeros_like(mask, dtype=dtype)
    additive[mask == 0] = float("-inf")

    loss_mask = torch.cat(
        [torch.zeros(batch_size, ref_seq_len, dtype=torch.bool, device=device), ~target_cond_mask],
        dim=1,
    )
    return SimpleNamespace(
        latent=combined_latents,
        timesteps=combined_timesteps,
        positions=positions,
        sigma=sigmas,
        context=embeds,
        context_mask=additive,
        video_targets=video_target,
        video_loss_mask=loss_mask,
        ref_seq_len=ref_seq_len,
    )


def test_single_slot_is_tensor_equal_to_the_pre_change_strategy() -> None:
    target = torch.randn(2, 3, 2, 2)
    ref = torch.randn(2, 2, 2, 2)
    strat = _make_ic()
    batch = _sample(target, [ref])

    torch.manual_seed(1234)
    legacy = _legacy_prepare(strat, batch, np.random.default_rng(0))
    torch.manual_seed(1234)
    new = strat.prepare_training_inputs(batch, rng=np.random.default_rng(0))

    assert new.ref_seq_len == legacy.ref_seq_len
    assert torch.equal(new.video.latent, legacy.latent)
    assert torch.equal(new.video.timesteps, legacy.timesteps)
    assert torch.equal(new.video.positions, legacy.positions)
    assert torch.equal(new.video.sigma, legacy.sigma)
    assert torch.equal(new.video.context, legacy.context)
    assert torch.equal(new.video.context_mask, legacy.context_mask)
    assert torch.equal(new.video_targets, legacy.video_targets)
    assert torch.equal(new.video_loss_mask, legacy.video_loss_mask)


def test_default_data_sources_is_the_untouched_2_3_literal() -> None:
    assert _make_ic().get_data_sources() == ["latents", "conditions", "reference_latents"]


def test_the_step_signature_default_matches_the_shared_constant() -> None:
    """``train/step.py`` spells the default as a LITERAL to keep its import closure torch + stdlib;
    weld it to the constant so the two cannot drift."""
    import inspect

    from signet_trainer.train.step import training_step

    default = inspect.signature(training_step).parameters["reference_sources"].default
    assert default == (REFERENCE_LATENT_DIRS[0],)


@pytest.mark.parametrize("n", [2, 3])
def test_n_slots_sum_on_every_axis(n: int) -> None:
    sources = list(REFERENCE_LATENT_DIRS[:n])
    target = torch.randn(2, 4, 2, 2)  # target latent [C=2, F=4, H=2, W=2] -> 16 tokens
    refs = [torch.randn(2, 1, 2, 2) for _ in range(n)]  # one latent frame each -> 4 tokens
    strat = _make_ic(sources=sources)
    inputs = strat.prepare_training_inputs(_sample(target, refs), rng=np.random.default_rng(0))

    ref_total = 4 * n
    target_seq = 16
    combined = ref_total + target_seq

    assert strat.get_data_sources() == ["latents", "conditions", *sources]
    assert inputs.ref_seq_len == ref_total
    assert tuple(inputs.video.latent.shape) == (1, combined, 2)
    assert tuple(inputs.video.timesteps.shape) == (1, combined)
    assert tuple(inputs.video.positions.shape) == (1, 3, combined, 2)
    assert tuple(inputs.video_loss_mask.shape) == (1, combined)
    # video_targets stays TARGET-ONLY -- a forgotten slice fails loud on shape (L-3).
    assert tuple(inputs.video_targets.shape) == (1, target_seq, 2)
    # EVERY prefix is out of the loss and clean at timestep 0.
    assert not inputs.video_loss_mask[:, :ref_total].any()
    assert torch.all(inputs.video.timesteps[:, :ref_total] == 0)
    assert torch.all(inputs.video_loss_mask[:, ref_total:])


def test_slot_order_is_preserved_in_the_prefix() -> None:
    """The ORDER is load-bearing (all prefixes sit at t=0, so order + content is the only signal)."""
    target = torch.randn(2, 4, 2, 2)
    ref_a = torch.full((2, 1, 2, 2), 1.0)
    ref_b = torch.full((2, 1, 2, 2), 7.0)
    strat = _make_ic(sources=list(REFERENCE_LATENT_DIRS[:2]))
    inputs = strat.prepare_training_inputs(
        _sample(target, [ref_a, ref_b]), rng=np.random.default_rng(0)
    )
    assert torch.all(inputs.video.latent[:, :4, :] == 1.0)
    assert torch.all(inputs.video.latent[:, 4:8, :] == 7.0)


def test_compute_loss_slices_the_whole_prefix() -> None:
    target = torch.randn(2, 4, 2, 2)
    refs = [torch.randn(2, 1, 2, 2) for _ in range(3)]
    strat = _make_ic(sources=list(REFERENCE_LATENT_DIRS[:3]))
    inputs = strat.prepare_training_inputs(_sample(target, refs), rng=np.random.default_rng(0))
    combined = inputs.video.latent.shape[1]
    loss = strat.compute_loss(inputs, torch.randn(1, combined, 2))
    assert loss.ndim == 0


def test_unknown_or_oversized_reference_sources_are_refused() -> None:
    with pytest.raises(ValueError, match="not ordered reference-latent dirs"):
        _make_ic(sources=["my_refs"])
    with pytest.raises(ValueError, match=f"1..{MAX_REFERENCE_SLOTS}"):
        _make_ic(sources=[])
    with pytest.raises(ValueError, match="unique"):
        _make_ic(sources=["reference_latents", "reference_latents"])


def test_loop_threads_the_slot_sources_and_defaults_to_legacy() -> None:
    legacy = ConditioningConfig(mode="ic_lora", conditioning_source="paired")
    assert reference_sources_for(legacy) == ("reference_latents",)
    assert build_conditioning_kwargs(legacy)["reference_sources"] == ("reference_latents",)

    three = ConditioningConfig(
        mode="ic_lora",
        conditioning_source="paired",
        references=[{"column": f"ref_{i}"} for i in (1, 2, 3)],
    )
    assert reference_sources_for(three) == REFERENCE_LATENT_DIRS
    kwargs = build_conditioning_kwargs(three)
    assert kwargs["reference_sources"] == REFERENCE_LATENT_DIRS
    assert kwargs["conditioning_mode"] == "ic_lora"


# ==================================================================================================
# 3. encode_reference_slots
# ==================================================================================================


class _RecordingComputeLatents:
    """A stub for upstream ``process_videos.compute_latents`` that records calls and writes .pt."""

    def __init__(self, *, files: int = 3, short_slot: int | None = None) -> None:
        self.calls: list[dict] = []
        self.files = files
        self.short_slot = short_slot

    def __call__(self, **kwargs) -> None:
        self.calls.append(kwargs)
        out = Path(kwargs["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        n = self.files
        if self.short_slot is not None and len(self.calls) - 1 == self.short_slot:
            n -= 1
        for i in range(n):
            (out / f"s{i}.pt").write_bytes(b"")


def _seed_target_latents(root: Path, n: int = 3) -> None:
    (root / "latents").mkdir(parents=True, exist_ok=True)
    for i in range(n):
        (root / "latents" / f"s{i}.pt").write_bytes(b"")


def test_encode_reference_slots_calls_upstream_once_per_slot_with_the_right_kwargs(
    tmp_path: Path,
) -> None:
    _seed_target_latents(tmp_path)
    stub = _RecordingComputeLatents()
    dirs = encode_reference_slots(
        stub,
        metadata_path=str(tmp_path / "metadata.jsonl"),
        main_media_column="media_path",
        slots=[("ref_1", 1), ("ref_2", 1)],
        target_buckets=[(25, 768, 1344)],
        output_root=str(tmp_path),
        model_path="/weights/ckpt.safetensors",
        video_vae_path=None,
        overwrite=True,
    )
    assert dirs == ["reference_latents", "reference_latents_2"]
    assert len(stub.calls) == 2
    for i, call in enumerate(stub.calls):
        # THE load-bearing kwarg: outputs are named after the TARGET media, so the slot .pt files
        # pair by rel path. Without it PrecomputedDataset drops every sample, silently.
        assert call["main_media_column"] == "media_path"
        assert call["video_column"] == f"ref_{i + 1}"
        # the slot's OWN geometry: the target canvas at the slot's frame count, NOT the target F.
        assert call["resolution_buckets"] == [(1, 768, 1344)]
        assert Path(call["output_dir"]) == tmp_path / REFERENCE_LATENT_DIRS[i]
        assert call["batch_size"] == 1
        assert call["vae_tiling"] is True
        assert call["overwrite"] is True
        assert call["model_path"] == "/weights/ckpt.safetensors"


def test_multi_bucket_targets_collapse_to_one_slot_bucket_for_an_image_reference(
    tmp_path: Path,
) -> None:
    _seed_target_latents(tmp_path)
    stub = _RecordingComputeLatents()
    encode_reference_slots(
        stub,
        metadata_path=str(tmp_path / "metadata.jsonl"),
        main_media_column="video",
        slots=[("ref_1", 1)],
        target_buckets=[(25, 352, 768), (49, 352, 768), (81, 352, 768)],
        output_root=str(tmp_path),
        model_path="/weights/ckpt.safetensors",
    )
    assert stub.calls[0]["resolution_buckets"] == [(1, 352, 768)]


def test_each_slot_encode_runs_inside_the_injected_gpu_memory_context(tmp_path: Path) -> None:
    """SHOULD-17: every call reloads the VAE, so upstream wraps its own reference pass; so do we."""
    import contextlib

    entered: list[int] = []

    @contextlib.contextmanager
    def _ctx():
        entered.append(1)
        yield None

    _seed_target_latents(tmp_path)
    encode_reference_slots(
        _RecordingComputeLatents(),
        metadata_path=str(tmp_path / "metadata.jsonl"),
        main_media_column="video",
        slots=[("ref_1", 1), ("ref_2", 1)],
        target_buckets=[(1, 768, 1344)],
        output_root=str(tmp_path),
        model_path="/weights/ckpt.safetensors",
        free_gpu_memory_context=_ctx,
    )
    assert len(entered) == 2


def test_a_short_slot_dir_is_refused_before_the_commit(tmp_path: Path) -> None:
    _seed_target_latents(tmp_path, n=3)
    stub = _RecordingComputeLatents(files=3, short_slot=1)
    with pytest.raises(RuntimeError, match="but the target"):
        encode_reference_slots(
            stub,
            metadata_path=str(tmp_path / "metadata.jsonl"),
            main_media_column="video",
            slots=[("ref_1", 1), ("ref_2", 1)],
            target_buckets=[(1, 768, 1344)],
            output_root=str(tmp_path),
            model_path="/weights/ckpt.safetensors",
        )


def test_upstream_reference_roles_in_the_dataset_are_refused() -> None:
    """S3, the container-side half of finding 1. The schema refuses a role NAME as a slot COLUMN;
    this refuses a reference role present in the DATASET alongside a slot list, which the config
    cannot see. `reference_video` -> `reference_latents/` IS slot 1's dir."""
    from signet_trainer.prep.ltx25_reference_encode import (
        UPSTREAM_REFERENCE_ROLES,
        assert_no_upstream_reference_roles,
    )

    # a clean dataset passes
    assert_no_upstream_reference_roles({"video": "media_path", "caption": "caption"})
    # ...as does one carrying roles that collide with NO slot dir
    assert_no_upstream_reference_roles(
        {"video": "video", "caption": "caption", "video_mask": "mask", "audio": "audio"}
    )

    for role in UPSTREAM_REFERENCE_ROLES:
        with pytest.raises(RuntimeError, match="reference-role column"):
            assert_no_upstream_reference_roles(
                {"video": "media_path", "caption": "caption", role: f"some_{role}_column"}
            )

    # the LEGACY alias resolves to the reference_video ROLE, and the message names the real COLUMN
    with pytest.raises(RuntimeError, match="ref_media_path"):
        assert_no_upstream_reference_roles(
            {"video": "video", "reference_video": "ref_media_path"}
        )


def test_slot_dirs_are_fixed_by_index() -> None:
    assert [slot_latents_dir(i) for i in range(MAX_REFERENCE_SLOTS)] == list(REFERENCE_LATENT_DIRS)
    with pytest.raises(ValueError, match="out of range"):
        slot_latents_dir(MAX_REFERENCE_SLOTS)


def test_malformed_slot_lists_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=f"1..{MAX_REFERENCE_SLOTS}"):
        encode_reference_slots(
            _RecordingComputeLatents(),
            metadata_path="m.jsonl",
            main_media_column="video",
            slots=[],
            target_buckets=[(1, 768, 1344)],
            output_root=str(tmp_path),
            model_path="ckpt",
        )
    with pytest.raises(ValueError, match="duplicate slot columns"):
        encode_reference_slots(
            _RecordingComputeLatents(),
            metadata_path="m.jsonl",
            main_media_column="video",
            slots=[("ref_1", 1), ("ref_1", 1)],
            target_buckets=[(1, 768, 1344)],
            output_root=str(tmp_path),
            model_path="ckpt",
        )


# ==================================================================================================
# 4. provenance
# ==================================================================================================


def test_provenance_omits_the_key_when_there_are_no_slots(tmp_path: Path) -> None:
    """BYTE-IDENTITY: a Stage-1 cache and a reference-free 2.5 encode keep the two-key payload."""
    write_provenance(str(tmp_path), ltx_generation="2.5", gemma_root="gemma-4-12b-it")
    assert read_provenance(str(tmp_path)) == {
        "ltx_generation": "2.5",
        "gemma_root": "gemma-4-12b-it",
    }
    assert "references" not in json.loads(
        (tmp_path / "PROVENANCE.json").read_text(encoding="utf-8")
    )


def test_provenance_records_the_slot_list_when_set(tmp_path: Path) -> None:
    records = reference_slot_records([("ref_1", 1), ("ref_2", 1)])
    assert records == [
        {"column": "ref_1", "latents_dir": "reference_latents", "frames": 1},
        {"column": "ref_2", "latents_dir": "reference_latents_2", "frames": 1},
    ]
    write_provenance(
        str(tmp_path), ltx_generation="2.5", gemma_root="g", references=records
    )
    assert read_provenance(str(tmp_path))["references"] == records


def test_cache_provenance_refuses_a_slot_list_mismatch(tmp_path: Path) -> None:
    two = reference_slot_records([("ref_1", 1), ("ref_2", 1)])
    write_provenance(str(tmp_path), ltx_generation="2.5", gemma_root="g", references=two)

    # same list -> passes
    assert_cache_provenance(
        str(tmp_path),
        configured_generation="2.5",
        configured_gemma_root="g",
        configured_references=two,
    )
    # a third slot -> refused
    three = reference_slot_records([("ref_1", 1), ("ref_2", 1), ("ref_3", 1)])
    with pytest.raises(ValueError, match="reference slots"):
        assert_cache_provenance(
            str(tmp_path),
            configured_generation="2.5",
            configured_gemma_root="g",
            configured_references=three,
        )
    # a REORDERED list -> refused (the order is load-bearing)
    swapped = reference_slot_records([("ref_2", 1), ("ref_1", 1)])
    with pytest.raises(ValueError, match="reference slots"):
        assert_cache_provenance(
            str(tmp_path),
            configured_generation="2.5",
            configured_gemma_root="g",
            configured_references=swapped,
        )


def test_a_stage_1_cache_is_refused_for_a_slot_bearing_train_config(tmp_path: Path) -> None:
    """The common case: ic_lora-on-2.5 against a cache with no reference latents at all."""
    write_provenance(str(tmp_path), ltx_generation="2.5", gemma_root="g")
    with pytest.raises(ValueError, match="reference slots"):
        assert_cache_provenance(
            str(tmp_path),
            configured_generation="2.5",
            configured_gemma_root="g",
            configured_references=reference_slot_records([("ref_1", 1)]),
        )


def test_a_slotless_config_against_a_slotless_cache_is_unchanged(tmp_path: Path) -> None:
    write_provenance(str(tmp_path), ltx_generation="2.5", gemma_root="g")
    assert_cache_provenance(
        str(tmp_path), configured_generation="2.5", configured_gemma_root="g"
    )


def test_incremental_encode_into_a_changed_slot_mapping_is_refused(tmp_path: Path) -> None:
    records = reference_slot_records([("ref_1", 1)])
    write_provenance(str(tmp_path), ltx_generation="2.5", gemma_root="g", references=records)
    (tmp_path / "latents").mkdir()
    # same mapping -> incremental re-encode allowed
    assert_output_dir_ready_for_ltx25_encode(
        str(tmp_path), gemma_root="g", overwrite=False, references=records
    )
    # a different column on the same slot -> the mixed-cache class, refused
    with pytest.raises(ValueError, match="refusing to encode"):
        assert_output_dir_ready_for_ltx25_encode(
            str(tmp_path),
            gemma_root="g",
            overwrite=False,
            references=reference_slot_records([("ref_other", 1)]),
        )
    # ... unless a FULL re-encode is requested
    assert_output_dir_ready_for_ltx25_encode(
        str(tmp_path),
        gemma_root="g",
        overwrite=True,
        references=reference_slot_records([("ref_other", 1)]),
    )


# ==================================================================================================
# 5. entrypoint / fns wiring (AST -- modal/*.py import ``modal`` at module scope)
# ==================================================================================================


def _fn_source(module_rel: str, fn_name: str) -> str:
    """The RAW source of ``fn_name``'s body: docstring excluded, ``#`` comments stripped.

    Raw rather than ``ast.unparse`` because unparse normalizes quoting (so a double-quoted literal
    would never match). Docstring- and comment-free because these assertions are about what the
    function DOES -- a phrase appearing in its prose, or in a comment ABOUT the call order, must
    not be able to satisfy a call-order check.
    """
    import re
    text = (_ROOT / "src" / "signet_trainer" / module_rel).read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                body = body[1:]
            assert body, f"{fn_name} has no body outside its docstring"
            body_src = "".join(lines[body[0].lineno - 1 : node.end_lineno])
            return re.sub(r"(?m)\s*#.*$", "", body_src)
    raise AssertionError(f"{fn_name} not found in {module_rel}")


def _fn_node(module_rel: str, fn_name: str) -> ast.FunctionDef:
    """The parsed ``FunctionDef`` for ``fn_name`` in ``module_rel``.

    Substring pins over `modal/*.py` proved too weak: the verifier's mutations x7/x8/x9 (preflight
    only slot 1; drop `free_gpu_memory_context=`; drop `references=` from `write_provenance`) all
    survived them, because the substrings were satisfied by OTHER lines -- an import, and a
    different call passing the same keyword. These helpers inspect the actual call nodes and their
    keywords, the way `tests/test_ltx25_entrypoint.py:188-215` already does for `preprocess_dataset`.
    """
    text = (_ROOT / "src" / "signet_trainer" / module_rel).read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            return node
    raise AssertionError(f"{fn_name} not found in {module_rel}")


def _callee_name(call: ast.Call) -> str:
    return getattr(call.func, "id", getattr(call.func, "attr", ""))


def _calls_to(node: ast.AST, callee: str) -> list[ast.Call]:
    """Every ``ast.Call`` to ``callee`` inside ``node``. An import of that NAME is not a Call, and a
    call to a DIFFERENT function passing the same keyword is a different callee -- which is exactly
    what the substring form could not tell apart."""
    return [
        n for n in ast.walk(node) if isinstance(n, ast.Call) and _callee_name(n) == callee
    ]


def _one_call_to(module_rel: str, fn_name: str, callee: str) -> ast.Call:
    calls = _calls_to(_fn_node(module_rel, fn_name), callee)
    assert len(calls) == 1, (
        f"expected exactly ONE {callee}(...) call in {module_rel}::{fn_name}, found {len(calls)}"
    )
    return calls[0]


def _kwargs_of(call: ast.Call) -> dict[str, ast.AST]:
    return {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}


def _entrypoint_source() -> str:
    return (_ROOT / "src" / "signet_trainer" / "modal" / "entrypoint.py").read_text(
        encoding="utf-8"
    )


def test_the_ltx25_preprocess_refusal_set_shrank_to_inpaint_and_a2v() -> None:
    src = _entrypoint_source()
    assert 'if cfg.conditioning.mode in ("inpaint", "audio_to_video"):' in src, (
        "the LTX-2.5 preprocess arm must refuse exactly inpaint/audio_to_video"
    )
    assert 'mode not in ("none", "single_frame", "multi_frame")' not in src, (
        "the ic_lora half of the Stage-1 refusal must be lifted, not narrowed in place"
    )


def test_the_entrypoint_threads_the_slot_list_into_the_preprocess_spawn() -> None:
    src = _entrypoint_source()
    assert "references=(" in src
    assert "[(slot.column, slot.frames) for slot in cfg.conditioning.references]" in src


def test_ltx25_preprocess_calls_the_pure_slot_encoder_in_the_right_order() -> None:
    src = _fn_source("modal/fns.py", "ltx25_preprocess")
    assert "encode_reference_slots" in src
    assert "_resolve_columns" in src and "detect_dataset_columns" in src
    # ORDER: the roles refusal precedes the canonical pass; the slot encodes sit between that pass
    # and write_provenance; write_provenance precedes the terminal Volume commit.
    assert src.index("assert_no_upstream_reference_roles(") < src.index("preprocess_dataset(")
    assert src.index("preprocess_dataset(") < src.index("encode_reference_slots(")
    assert src.index("encode_reference_slots(") < src.index("write_provenance(")
    assert src.index("write_provenance(") < src.index("dataset_vol.commit()")


def test_the_slot_encoder_call_passes_every_load_bearing_kwarg() -> None:
    """AST-KEYWORD pin (verifier mutation x8). The substring form was satisfied by the
    `from ltx_trainer.gpu_utils import free_gpu_memory_context` line one row above, so dropping the
    KWARG went unnoticed -- and without it every slot's `compute_latents` reloads the VAE with the
    previous one still resident."""
    call = _one_call_to("modal/fns.py", "ltx25_preprocess", "encode_reference_slots")
    kwargs = _kwargs_of(call)

    ctx = kwargs.get("free_gpu_memory_context")
    assert ctx is not None, (
        "encode_reference_slots(...) must be passed free_gpu_memory_context= : every per-slot "
        "compute_latents reloads the VAE, and upstream wraps its own reference pass for exactly "
        "this reason (process_dataset.py:186)"
    )
    assert getattr(ctx, "id", None) == "free_gpu_memory_context", (
        "free_gpu_memory_context= must be upstream's own context manager, not None or a stand-in"
    )

    # the rest of the load-bearing kwargs, by NAME and by VALUE where the value is the whole point
    # (ast.unparse normalizes quoting, hence the single quotes in the expected strings)
    assert ast.unparse(kwargs["main_media_column"]) == "dataset_roles['video']", (
        "main_media_column= must be the RESOLVED target video column: compute_latents names its "
        "outputs after it, so a wrong value un-pairs every sample rather than failing"
    )
    assert ast.unparse(kwargs["slots"]) == "reference_slots"
    assert ast.unparse(kwargs["output_root"]) == "output_dir"
    assert ast.unparse(kwargs["overwrite"]) == "overwrite"
    assert "target_buckets" in kwargs and "model_path" in kwargs


def test_the_provenance_call_records_the_slot_list() -> None:
    """AST-KEYWORD pin (verifier mutation x9). The substring `references=reference_records` was
    satisfied by the `assert_output_dir_ready_for_ltx25_encode(...)` call further up, so dropping
    it from `write_provenance` went unnoticed -- and a cache encoded WITH slots would then be
    stamped as slot-less, which `assert_cache_provenance` refuses at the next train run."""
    call = _one_call_to("modal/fns.py", "ltx25_preprocess", "write_provenance")
    kwargs = _kwargs_of(call)
    assert "references" in kwargs, (
        "write_provenance(...) must record the slot list: without it the cache is stamped "
        "slot-less and assert_cache_provenance refuses the very run that produced it"
    )
    assert ast.unparse(kwargs["references"]) == "reference_records"
    assert ast.unparse(kwargs["ltx_generation"]) == "'2.5'"

    # the same value must reach the pre-encode mixed-cache gate, or a re-encode refuses itself
    gate = _one_call_to(
        "modal/fns.py", "ltx25_preprocess", "assert_output_dir_ready_for_ltx25_encode"
    )
    assert ast.unparse(_kwargs_of(gate)["references"]) == "reference_records"


def test_ltx25_preprocess_refuses_an_upstream_reference_role_before_encoding() -> None:
    """The refusal must be CALLED, and called before the canonical pass -- the pure function
    existing is not the same as it running."""
    call = _one_call_to("modal/fns.py", "ltx25_preprocess", "assert_no_upstream_reference_roles")
    assert ast.unparse(call.args[0]) == "dataset_roles"
    src = _fn_source("modal/fns.py", "ltx25_preprocess")
    assert src.index("assert_no_upstream_reference_roles(") < src.index("preprocess_dataset(")


def test_ltx25_train_builds_the_slot_dataset_and_lifts_the_ic_lora_refusal() -> None:
    src = _fn_source("modal/fns.py", "ltx25_train")
    assert 'conditioning.mode in ("inpaint", "audio_to_video")' in src
    assert "_PRECOMPUTED_SOURCE_OUTPUT_KEYS[name]" in src
    assert "get_data_sources()" in src
    assert "strict=config.data.strict_precomputed_pairing" in src
    assert "assert_reference_slot_latents" in src
    assert "configured_references=" in src
    # the 2.3 clip-aligned preflight must NOT be CALLED here (it refuses ref_f != tgt_f, which is
    # the normal shape for an image reference against a clip target)
    assert "assert_paired_reference(" not in src


def test_ltx25_train_preflights_every_slot_not_just_the_first() -> None:
    """AST pin on the LOOP (verifier mutation x7). Nothing pinned that the preflight covers every
    slot: `_reference_sources[:1]` preflighted slot 1 and passed the whole suite, so a slot-2/3
    geometry mismatch would have reached the training loop."""
    node = _fn_node("modal/fns.py", "ltx25_train")
    loops = [
        n
        for n in ast.walk(node)
        if isinstance(n, ast.For) and "_reference_sources" in ast.unparse(n.iter)
    ]
    assert len(loops) == 1, f"expected ONE preflight loop over _reference_sources, found {len(loops)}"
    loop = loops[0]

    # the iterable must be the WHOLE tuple: enumerate(_reference_sources), never a slice of it
    assert isinstance(loop.iter, ast.Call) and _callee_name(loop.iter) == "enumerate"
    iterated = loop.iter.args[0]
    assert isinstance(iterated, ast.Name) and iterated.id == "_reference_sources", (
        "the preflight must iterate the whole _reference_sources tuple; "
        f"got {ast.unparse(iterated)!r} -- a slice preflights only some slots"
    )

    # ...and the body must actually preflight
    assert _calls_to(loop, "assert_reference_slot_latents"), (
        "the loop body must call assert_reference_slot_latents for each slot"
    )


def test_the_source_registry_carries_every_slot_dir() -> None:
    """Parsed as a LITERAL, the same way tests/test_h3_preprocess_wiring.py does."""
    src = (_ROOT / "src" / "signet_trainer" / "modal" / "fns.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    mapping = None
    for node in tree.body:
        target = getattr(node, "target", None)
        if getattr(target, "id", None) == "_PRECOMPUTED_SOURCE_OUTPUT_KEYS":
            mapping = ast.literal_eval(node.value)
    assert mapping is not None
    for dir_name, key in zip(REFERENCE_LATENT_DIRS, REFERENCE_BATCH_KEYS, strict=True):
        assert mapping[dir_name] == key


# ==================================================================================================
# 6. dryrun
# ==================================================================================================


def test_legacy_ic_lora_pricing_is_unchanged() -> None:
    cfg = load_config(_CONFIGS / "ltx23_ic_lora.example.yaml")
    width, height, frames = cfg.training_dims
    assert ic_lora_reference_seq_len(cfg) == compute_seq_len(width, height, frames)


def test_multi_reference_pricing_is_the_sum_over_slots() -> None:
    cfg = load_config(_MULTIREF_SEQ_YAML)
    width, height, _frames = cfg.training_dims
    one_image_ref = compute_seq_len(width, height, 1)
    assert ic_lora_reference_seq_len(cfg) == 3 * one_image_ref

    mi = build_dryrun_inputs(cfg)
    target_seq = compute_seq_len(*cfg.training_dims)
    assert mi.ref_seq_len == 3 * one_image_ref
    combined = 3 * one_image_ref + target_seq
    assert tuple(mi.video.latent.shape)[1] == combined
    assert tuple(mi.video_targets.shape)[1] == target_seq
    assert not mi.video_loss_mask[:, : mi.ref_seq_len].any()


def test_the_per_slot_preflight_accepts_an_image_ref_against_a_clip_target() -> None:
    """The exact pairing the 2.3 ``assert_paired_reference`` refuses -- and must keep refusing."""
    from signet_trainer.dryrun.shapes import assert_paired_reference

    ref = (128, 1, 24, 42)  # one latent frame
    tgt = (128, 4, 24, 42)  # 25 pixel frames -> 4 latent frames
    assert_reference_slot_latents(ref, tgt, frames=1, downscale_factor=1)
    with pytest.raises(ValueError, match="length mismatch"):
        assert_paired_reference(ref, tgt, 1)


def test_the_per_slot_preflight_refuses_a_wrong_length_or_geometry() -> None:
    tgt = (128, 4, 24, 42)
    with pytest.raises(ValueError, match="latent frame"):
        assert_reference_slot_latents((128, 4, 24, 42), tgt, frames=1)
    with pytest.raises(ValueError, match="not an exact integer multiple|declared"):
        assert_reference_slot_latents((128, 1, 17, 42), tgt, frames=1)


# ==================================================================================================
# 7. retry (issue #85)
# ==================================================================================================


def test_the_two_ltx25_arms_are_priceable() -> None:
    assert ARM_MAX_RETRIES["ltx25_preprocess"] == 0
    assert ARM_MAX_RETRIES["ltx25_train"] == 10


def test_resolve_arm_routes_on_the_generation() -> None:
    assert resolve_arm("preprocess", "ltx", "2.5") == "ltx25_preprocess"
    assert resolve_arm("train", "ltx", "2.5") == "ltx25_train"
    # the default keeps every existing call site byte-identical
    assert resolve_arm("preprocess", "ltx") == "preprocess"
    assert resolve_arm("train", "ltx") == "train"
    assert resolve_arm("preprocess", "ltx", "2.3") == "preprocess"
    assert resolve_arm("train", "ltx", "2.3") == "train"
    # sample on 2.5 is refused pre-dispatch by mode_gate, but the cost print above that refusal
    # still needs a priceable answer -- the same shape as the wan branch.
    assert resolve_arm("sample", "ltx", "2.5") == "sample"
    # the CPU arms are generation-agnostic
    assert resolve_arm("fuse", "ltx", "2.5") == "fuse"
    assert resolve_arm("restore", "ltx", "2.5") == "restore"
    assert resolve_arm("backup", "ltx", "2.5") == "backup_sync"
    # the generation must not leak into another family's routing
    assert resolve_arm("train", "h3", "2.5") == "h3_train"
    assert resolve_arm("train", "qwen_edit", "2.5") == "qwen_edit_train"
    assert resolve_arm("train", "wan", "2.5") == "wan_train"
    # every resolvable triple is priceable
    for mode in ("train", "sample", "preprocess", "fuse", "restore", "backup"):
        for family in ("ltx", "h3", "qwen_edit", "wan"):
            for generation in ("2.3", "2.5"):
                assert resolve_arm(mode, family, generation) in ARM_MAX_RETRIES


def test_the_entrypoint_prices_the_generation_aware_arm() -> None:
    src = _entrypoint_source()
    assert "resolve_arm(mode, cfg.model.family, cfg.model.ltx_generation)" in src
