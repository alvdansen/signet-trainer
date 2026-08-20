"""Family #5 Modal surface — the CPU-testable half: params threading, readiness, prep constants.

The metered arms themselves (``qwen_image_preprocess`` / ``qwen_image_train``) execute only in a
container; what a laptop CAN prove is the threading contract (every required kwarg supplied from a
validated config, refusals naming the missing field), the readiness gate, the retry-policy weld
(``tests/test_retry_policy.py``), the image-closure pin (``test_modal_image_config_closure.py``)
and the prep module's pure functions — including the template-parity check, exercised here with a
REAL tokenizer-shaped fake so the arithmetic is behavioural rather than assumed.

⚠ No test here drives ``entrypoint.main()`` — that path books the real spend ledger
(``.planning/``, the documented trap); the helper-level surface is the house-precedent coverage
(the wan fence is tested the same way).
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from signet_trainer.config.load import load_config  # noqa: E402
from signet_trainer.prep.qwen_image_encode import (  # noqa: E402
    QWEN_IMAGE_PRECOMPUTED_DIRS,
    QWEN_IMAGE_PROMPT_TEMPLATE,
    QWEN_IMAGE_PROMPT_TEMPLATE_START_IDX,
    assert_qwen_image_cache_complete,
    assert_qwen_image_template_parity,
    qwen_image_text_cache_key,
    write_qwen_image_precomputed,
)

_EXAMPLE = Path(__file__).resolve().parents[1] / "configs" / "qwen_image.example.yaml"


def _entrypoint():
    """FUNCTION-LOCAL on purpose: importing signet_trainer.modal.entrypoint pulls the modal SDK
    into sys.modules at pytest COLLECTION time, which pollutes the dryrun import-tier test
    (test_dryrun_shapes) that asserts modal stays out of the shapes closure. The behavioural
    entrypoint tests keep their imports inside the test body for the same reason."""
    from signet_trainer.modal import entrypoint

    return entrypoint


# ------------------------------------------------------------------- params threading


def test_encode_params_threads_all_ten_required_kwargs_from_the_example():
    params = _entrypoint()._qwen_image_encode_params(load_config(_EXAMPLE))
    assert params is not None
    assert set(params) == {
        "metadata_path",
        "output_dir",
        "cache_text_embeddings",
        "text_embed_dim",
        "target_width",
        "target_height",
        "model_id",
        "vae_id",
        "text_encoder_id",
        "pipeline_root_id",
    }
    assert params["target_width"] == 1024 and params["target_height"] == 1024
    assert params["pipeline_root_id"] == "qwen-image"


def test_encode_params_is_none_for_other_families():
    cfg = load_config(_EXAMPLE)
    object.__setattr__(cfg.model, "family", "ltx")  # bypass frozen for the guard check only
    assert _entrypoint()._qwen_image_encode_params(cfg) is None


def test_encode_params_refuses_a_missing_vae_id_by_name():
    cfg = load_config(_EXAMPLE)
    object.__setattr__(cfg.model, "vae_id", None)
    with pytest.raises(SystemExit, match="model.vae_id"):
        _entrypoint()._qwen_image_encode_params(cfg)


def test_encode_params_refuses_a_missing_pipeline_root_naming_the_tokenizer():
    cfg = load_config(_EXAMPLE)
    object.__setattr__(cfg.model, "pipeline_root_id", None)
    with pytest.raises(SystemExit, match="TOKENIZER"):
        _entrypoint()._qwen_image_encode_params(cfg)


# ------------------------------------------------------------------- stage readiness


def test_stage_readiness_passes_for_both_served_modes():
    ep = _entrypoint()
    ep._qwen_image_stage_readiness("preprocess")
    ep._qwen_image_stage_readiness("train")


def test_sample_is_not_a_readiness_mode_because_the_arm_is_fenced():
    """The DEFERRED render arm: 'sample' deliberately has no module list — the entrypoint fence
    fires before readiness would ever be consulted."""
    with pytest.raises(KeyError):
        _entrypoint()._qwen_image_stage_readiness("sample")


# ------------------------------------------------------------------- prep pure functions


class _FakeTokenizer:
    """Tokenizes by whitespace — enough to make the parity arithmetic behavioural."""

    def __init__(self, prefix_tokens: int) -> None:
        self.prefix_tokens = prefix_tokens

    def __call__(self, text, **kwargs):
        del text, kwargs
        return {"input_ids": list(range(self.prefix_tokens))}


def test_template_parity_passes_at_the_transcribed_drop_index_and_fails_off_it():
    ok = assert_qwen_image_template_parity(
        _FakeTokenizer(QWEN_IMAGE_PROMPT_TEMPLATE_START_IDX)
    )
    assert "parity OK" in ok
    with pytest.raises(RuntimeError, match="template-parity FAILED"):
        assert_qwen_image_template_parity(
            _FakeTokenizer(QWEN_IMAGE_PROMPT_TEMPLATE_START_IDX + 1)
        )


def test_the_template_is_the_base_one_not_edits():
    """The #1 correctness risk, pinned: base template + drop 34, no vision blocks anywhere."""
    assert QWEN_IMAGE_PROMPT_TEMPLATE_START_IDX == 34
    assert "Describe the image by detailing" in QWEN_IMAGE_PROMPT_TEMPLATE
    assert "<|vision_start|>" not in QWEN_IMAGE_PROMPT_TEMPLATE  # Edit's picture blocks


def test_cache_key_varies_by_caption_and_encoder_only():
    a = qwen_image_text_cache_key(caption="x", text_encoder_id="e1")
    assert a == qwen_image_text_cache_key(caption="x", text_encoder_id="e1")
    assert a != qwen_image_text_cache_key(caption="y", text_encoder_id="e1")
    assert a != qwen_image_text_cache_key(caption="x", text_encoder_id="e2")


def _latent_payload():
    return {
        "latents": torch.zeros(16, 1, 8, 8),
        "num_frames": 1,
        "height": 64,
        "width": 64,
    }


def _text_payload():
    return {"prompt_embeds": torch.zeros(1, 4, 8), "prompt_embeds_mask": torch.ones(1, 4)}


def test_writer_writes_both_sources_at_the_same_rel(tmp_path):
    written = write_qwen_image_precomputed(
        tmp_path, "a/b.png", target=_latent_payload(), text=_text_payload()
    )
    assert set(written) == set(QWEN_IMAGE_PRECOMPUTED_DIRS)
    for path in written.values():
        assert path.is_file() and path.name == "b.pt"


def test_writer_refuses_a_partial_latent_payload(tmp_path):
    bad = _latent_payload()
    del bad["num_frames"]
    with pytest.raises(ValueError, match="num_frames"):
        write_qwen_image_precomputed(tmp_path, "a/b.png", target=bad)


def test_cache_census_passes_complete_and_names_the_gap(tmp_path):
    for rel in ("a/1.png", "a/2.png"):
        write_qwen_image_precomputed(
            tmp_path, rel, target=_latent_payload(), text=_text_payload()
        )
    assert "2 sample(s)" in assert_qwen_image_cache_complete(tmp_path, ["a/1.png", "a/2.png"])
    # one source missing one rel -> the guard names the dir; PrecomputedDataset would have
    # silently dropped the sample instead.
    (tmp_path / "qwen_image_conditions" / "a" / "2.pt").unlink()
    with pytest.raises(RuntimeError, match="qwen_image_conditions"):
        assert_qwen_image_cache_complete(tmp_path, ["a/1.png", "a/2.png"])
