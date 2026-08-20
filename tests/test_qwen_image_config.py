"""Family #5 config surface: the family loads, the guards fire, the defaults resolve.

Behavioural: every test loads a real config through ``SignetConfig`` (or the shipped example
through ``load_config``) and asserts on the OUTCOME — never on source text.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from signet_trainer.config.load import load_config
from signet_trainer.config.schema import (
    QWEN_EDIT_LORA_TARGET_REGEX,
    QwenImageConfig,
    SignetConfig,
)

_EXAMPLE = Path(__file__).resolve().parents[1] / "configs" / "qwen_image.example.yaml"


def _payload(**overrides) -> dict:
    base: dict = {
        "training_dims": [1024, 1024, 1],
        "data": {
            "preprocessed_data_root": "/dataset/.precomputed_qwen_image_r1",
            "resolution_buckets": ["1024x1024x1"],
        },
        "lora": {"rank": 42, "alpha": 42},
        "training": {"max_steps": 100, "seed": 42},
        "model": {
            "family": "qwen_image",
            "pipeline_root_id": "qwen-image",
            "model_id": "qwen-image/transformer",
            "text_encoder_id": "qwen-image/text_encoder",
            "vae_id": "qwen-image/vae",
        },
        "validation": {"frame_count": 1},
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key].update(value)
        else:
            base[key] = value
    return base


def test_the_shipped_example_loads_and_resolves_the_family_default_targets():
    cfg = load_config(_EXAMPLE)
    assert cfg.model.family == "qwen_image"
    # Omitted target_modules resolves to the SAME 14-leaf regex as qwen_edit (same transformer;
    # the Bruno prime measured 840 modules / 1680 tensors on these weights).
    assert cfg.resolved_lora_targets() == QWEN_EDIT_LORA_TARGET_REGEX


def test_a_minimal_payload_loads():
    cfg = SignetConfig.model_validate(_payload())
    assert cfg.model.family == "qwen_image"
    assert cfg.qwen_image == QwenImageConfig()


def test_reverse_guard_refuses_qwen_image_fields_under_another_family():
    payload = _payload(qwen_image={"prompt_tokens_estimate": 128})
    payload["model"] = {"family": "ltx", "model_id": "ltx-video-2b-v0.9.safetensors"}
    payload["validation"] = {}
    with pytest.raises((ValidationError, ValueError), match="qwen_image field"):
        SignetConfig.model_validate(payload)


def test_frames_pin_names_this_family_not_qwen_edit():
    with pytest.raises((ValidationError, ValueError), match="qwen_image"):
        SignetConfig.model_validate(_payload(training_dims=[1024, 1024, 9]))


def test_video_bucket_is_refused():
    with pytest.raises((ValidationError, ValueError), match="resolution_buckets"):
        SignetConfig.model_validate(_payload(data={"resolution_buckets": ["1024x1024x49"]}))


def test_conditioning_mode_is_refused_pointing_at_qwen_edit():
    with pytest.raises((ValidationError, ValueError), match="model.family: qwen_edit"):
        SignetConfig.model_validate(_payload(conditioning={"mode": "single_frame"}))


def test_default_frame_count_49_is_refused_with_the_fix_named():
    payload = _payload()
    payload["validation"] = {}  # REPLACE, not merge — the shared default frame_count is 49
    with pytest.raises((ValidationError, ValueError), match=r"validation.frame_count: 1"):
        SignetConfig.model_validate(payload)


def test_caption_dropout_is_ALLOWED_on_this_family():
    """The deliberate divergence from qwen_edit (which refuses a non-zero rate outright)."""
    cfg = SignetConfig.model_validate(_payload(qwen_image={"caption_dropout_rate": 0.25}))
    assert cfg.qwen_image.caption_dropout_rate == 0.25


def test_timestep_std_is_refused_naming_the_family():
    with pytest.raises((ValidationError, ValueError), match="timestep_std"):
        SignetConfig.model_validate(_payload(training={"max_steps": 100, "timestep_std": 0.5}))


def test_warm_start_requires_the_family_default_targets():
    payload = _payload(training={"max_steps": 100, "init_adapter_path": "outputs/r1/step-3000"})
    # An explicit list COVERING all fourteen leaves — passes the coverage gate (which runs first)
    # while still differing from the family-default regex, which is exactly the case the
    # interlock exists for: covering is not the same as matching the module set.
    payload["lora"]["target_modules"] = [
        "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
        "attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj", "attn.to_add_out",
        "img_mlp.net.0.proj", "img_mlp.net.2", "txt_mlp.net.0.proj", "txt_mlp.net.2",
        "img_mod.1", "txt_mod.1",
    ]
    with pytest.raises((ValidationError, ValueError), match="SHAPE-IDENTICAL"):
        SignetConfig.model_validate(payload)


def test_ltx_target_list_is_refused_by_coverage():
    """The dual-stream MMDiT has no attn1/attn2/ff paths — the LTX list matches zero modules and
    dies at config load, not on a metered GPU."""
    payload = _payload()
    payload["lora"]["target_modules"] = ["attn1.to_q", "attn1.to_k"]
    with pytest.raises((ValidationError, ValueError)):
        SignetConfig.model_validate(payload)


def test_vae_and_pipeline_root_ids_are_legal_on_this_family():
    cfg = SignetConfig.model_validate(_payload())
    assert cfg.model.vae_id == "qwen-image/vae"
    assert cfg.model.pipeline_root_id == "qwen-image"


def test_row_ceiling_defaults_off_and_refuses_when_set_and_exceeded():
    cfg = SignetConfig.model_validate(_payload())
    assert cfg.qwen_image.max_packed_rows == 0  # DISABLED — unmeasured
    with pytest.raises((ValidationError, ValueError), match="row"):
        # 1024x1024 prices 4096 target rows + 256 text = 4352 > 100
        SignetConfig.model_validate(_payload(qwen_image={"max_packed_rows": 100}))
