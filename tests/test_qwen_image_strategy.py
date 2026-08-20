"""Family #5 (base Qwen-Image T2I): geometry, strategy, and the copied-helper equality pins.

Three groups, behavioural not structural:

1. **Equality pins** — ``conditioning/qwen_image.py`` COPIES qwen_edit's private tensor helpers
   (house doctrine: no cross-family private imports; the H3_LORA_TARGET_REGEX precedent is
   "duplication enforced by TEST, never by a cross-import"). These tests feed identical payloads to
   both families' helpers and assert identical outputs — the drift alarm the doctrine requires.
2. **Layout math** — ``qwen_image_packed_layout`` prices target + text with no control block.
3. **Strategy behaviour** — noising direction, velocity target, whole-stream loss, the
   single-legal-length guard. Mutation notes on the load-bearing ones state WHICH edit turns them
   red.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from signet_trainer.conditioning.qwen_edit import (  # noqa: E402
    _latent_grid as edit_latent_grid,
    _masked_velocity_loss as edit_masked_velocity_loss,
    _rows_and_grid as edit_rows_and_grid,
    _text_payload as edit_text_payload,
)
from signet_trainer.conditioning.qwen_edit_packing import qwen_edit_image_rows  # noqa: E402
from signet_trainer.conditioning.qwen_image import (  # noqa: E402
    QWEN_IMAGE_DATA_SOURCES,
    QwenImageModelInputs,
    QwenImageStrategy,
    _latent_grid,
    _masked_velocity_loss,
    _rows_and_grid,
    _text_payload,
)
from signet_trainer.conditioning.qwen_image_geometry import (  # noqa: E402
    QwenImagePackedLayout,
    qwen_image_packed_layout,
)

# A tiny valid latent: [C=16, F=1, H=8, W=8] -> grid (8, 8) -> (4 * 4) = 16 packed rows of 64.
_C, _H, _W = 16, 8, 8
_ROWS = (_H // 2) * (_W // 2)


def _latent(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(_C, 1, _H, _W, generator=g)


def _text(n_tokens: int = 7, pad_to: int = 10, dim: int = 8) -> dict:
    g = torch.Generator().manual_seed(99)
    mask = torch.zeros(1, pad_to, dtype=torch.int64)
    mask[:, :n_tokens] = 1
    return {
        "prompt_embeds": torch.randn(1, pad_to, dim, generator=g),
        "prompt_embeds_mask": mask,
    }


def _strategy(**kw) -> QwenImageStrategy:
    kw.setdefault("pack_fn", qwen_edit_image_rows)
    kw.setdefault("device", "cpu")
    kw.setdefault("dtype", torch.float32)
    return QwenImageStrategy(**kw)


def _batch(sigma: float = 0.5, *, noise: torch.Tensor | None = None, seed: int = 0) -> dict:
    b: dict = {
        "qwen_image_latents": {"latents": _latent(seed)},
        "qwen_image_conditions": _text(),
        "sigma": torch.tensor([sigma]),
    }
    if noise is not None:
        b["noise"] = noise
    return b


# ------------------------------------------------------- 1. copied-helper equality pins (drift alarm)


def test_latent_grid_copy_matches_qwen_edit():
    t = _latent()
    assert _latent_grid(t, "x") == edit_latent_grid(t, "x") == (_H, _W)


def test_rows_and_grid_copy_matches_qwen_edit_on_latent_form():
    t = _latent()
    ours, ours_grid = _rows_and_grid({"latents": t}, "x", qwen_edit_image_rows)
    theirs, theirs_grid = edit_rows_and_grid({"latents": t}, "x", qwen_edit_image_rows)
    assert ours_grid == theirs_grid == (_H // 2, _W // 2)
    assert torch.equal(ours, theirs)


def test_rows_and_grid_copy_matches_qwen_edit_on_rows_form():
    rows = torch.randn(1, _ROWS, 64)
    payload = {"rows": rows, "latent_hw": (_H, _W)}
    ours, og = _rows_and_grid(payload, "x", None)
    theirs, tg = edit_rows_and_grid(payload, "x", None)
    assert og == tg and torch.equal(ours, theirs)


def test_text_payload_copy_matches_qwen_edit():
    p = _text()
    oe, om = _text_payload(p, "x")
    te, tm = edit_text_payload(p, "x")
    assert torch.equal(oe, te) and torch.equal(om, tm)
    assert om.dtype == torch.int64  # the integer-mask contract (DIVERGE #2 in qwen_edit)


def test_masked_velocity_loss_copy_matches_qwen_edit():
    g = torch.Generator().manual_seed(3)
    pred = torch.randn(1, _ROWS, 64, generator=g)
    tgt = torch.randn(1, _ROWS, 64, generator=g)
    mask = torch.ones(1, _ROWS, dtype=torch.bool)
    assert torch.equal(_masked_velocity_loss(pred, tgt, mask),
                       edit_masked_velocity_loss(pred, tgt, mask))


# --------------------------------------------------------------------------- 2. layout math


class _Duck:
    prompt_tokens_estimate = 128


def test_layout_prices_target_plus_text_and_nothing_else():
    lay = qwen_image_packed_layout((1024, 1024, 1), _Duck())
    assert lay == QwenImagePackedLayout(n_target_image=4096, n_text=128, total=4224)
    assert lay.n_image_stream == 4096  # no control block: image stream IS the target
    assert "no control block" in lay.describe()


def test_layout_refuses_multi_frame():
    with pytest.raises(ValueError, match="EXACTLY 1"):
        qwen_image_packed_layout((1024, 1024, 49), _Duck())


def test_layout_refuses_nonpositive_prompt_tokens():
    class Bad:
        prompt_tokens_estimate = 0

    with pytest.raises(ValueError, match="prompt_tokens_estimate"):
        qwen_image_packed_layout((1024, 1024, 1), Bad())


# ------------------------------------------------------------------ 3. strategy behaviour


def test_data_sources_are_two_and_family_prefixed():
    assert QwenImageStrategy(device="cpu").get_data_sources() == list(QWEN_IMAGE_DATA_SOURCES)
    assert all(s.startswith("qwen_image_") for s in QWEN_IMAGE_DATA_SOURCES)
    assert len(QWEN_IMAGE_DATA_SOURCES) == 2  # no control source


def test_noising_is_noise_ward_and_velocity_is_noise_minus_target():
    """THE load-bearing math test.

    ``noisy = (1-σ)·x0 + σ·ε`` (σ=1 is pure noise) and ``target = ε − x0`` (ai-toolkit base arch,
    ``qwen_image.py:389-392``).

    MUTATION: flip the interpolation to ``σ·x0 + (1-σ)·ε`` → the first assert goes red; flip the
    velocity to ``x0 − ε`` → the second goes red.
    """
    x0 = _latent(seed=1)
    packed_x0 = qwen_edit_image_rows(x0)
    noise = torch.randn_like(packed_x0)
    sigma = 0.25
    inputs = _strategy().prepare_training_inputs(_batch(sigma, noise=noise, seed=1))
    expected_noisy = (1 - sigma) * packed_x0 + sigma * noise
    assert torch.allclose(inputs.video.latent, expected_noisy, atol=1e-6)
    assert torch.allclose(inputs.video_targets, noise - packed_x0, atol=1e-6)


def test_loss_mask_covers_the_whole_image_stream():
    """T2I has no conditioning block to exclude — every row is in the loss.

    MUTATION: build the mask as a prefix (e.g. first half True) → red.
    """
    inputs = _strategy().prepare_training_inputs(_batch())
    assert inputs.video_loss_mask.shape == (1, _ROWS)
    assert bool(inputs.video_loss_mask.all())
    assert inputs.target_seq_len == _ROWS


def test_img_shapes_is_a_single_block_and_txt_seq_lens_is_the_mask_sum():
    inputs = _strategy().prepare_training_inputs(_batch())
    assert inputs.img_shapes == ((1, _H // 2, _W // 2),)
    assert inputs.txt_seq_lens == (7,)  # _text() marks 7 of 10 tokens valid
    kwargs = inputs.transformer_kwargs()
    assert kwargs["img_shapes"] == [[(1, _H // 2, _W // 2)]]
    assert kwargs["txt_seq_lens"] == [7]
    assert kwargs["guidance"] is None
    assert kwargs["return_dict"] is False


def test_compute_loss_accepts_exactly_the_stream_length_and_matches_hand_math():
    strat = _strategy()
    inputs = strat.prepare_training_inputs(_batch())
    pred = torch.randn(1, _ROWS, 64)
    loss = strat.compute_loss(inputs, pred)
    hand = (pred.float() - inputs.video_targets.float()).pow(2).mean()
    assert torch.allclose(loss, hand, atol=1e-6)


def test_compute_loss_refuses_any_other_length():
    """The single-legal-length guard. qwen_edit admits two lengths (full sequence or read-back
    prefix); T2I collapses them to one — a LONGER output can only mean a sequence this strategy
    did not build, and slicing it would train against misaligned rows.

    MUTATION: relax the equality to ``>= target_seq_len`` and slice → the +4 case goes green → red
    here.
    """
    strat = _strategy()
    inputs = strat.prepare_training_inputs(_batch())
    for rows in (_ROWS + 4, _ROWS - 4):
        with pytest.raises(ValueError, match="exactly one legal output length|T2I image stream"):
            strat.compute_loss(inputs, torch.randn(1, rows, 64))


def test_sigma_is_never_defaulted_but_an_explicit_zero_is_a_value():
    strat = _strategy()
    b = _batch()
    del b["sigma"]
    with pytest.raises(ValueError, match="no 'sigma' and no sigma_fn"):
        strat.prepare_training_inputs(b)
    # An EXPLICIT 0.0 is an operator's value, not a default — it must pass.
    inputs = strat.prepare_training_inputs(_batch(0.0, noise=torch.zeros(1, _ROWS, 64)))
    assert torch.allclose(inputs.video.latent, qwen_edit_image_rows(_latent()), atol=1e-6)


def test_unpacked_latent_without_pack_fn_is_refused_naming_this_family():
    strat = _strategy(pack_fn=None)
    with pytest.raises(ValueError, match="QwenImageStrategy"):
        strat.prepare_training_inputs(_batch())


def test_caption_dropout_swaps_and_flags_or_refuses_without_an_empty():
    empty = _text(n_tokens=2, pad_to=4)
    strat = _strategy(caption_dropout_rate=1.0, empty_text_conditions=empty)
    inputs = strat.prepare_training_inputs(_batch())
    assert inputs.caption_dropped is True
    assert inputs.txt_seq_lens == (2,)  # the EMPTY caption's length — swapped, not zeroed
    with pytest.raises(ValueError, match="empty-caption conditioning"):
        _strategy(caption_dropout_rate=1.0).prepare_training_inputs(_batch())


def test_row_ceiling_is_enforced():
    with pytest.raises(ValueError, match="ceiling"):
        _strategy(max_packed_rows=_ROWS - 1).prepare_training_inputs(_batch())


def test_model_inputs_is_still_the_shared_contract():
    from signet_trainer.conditioning.strategy import ModelInputs

    inputs = _strategy().prepare_training_inputs(_batch())
    assert isinstance(inputs, ModelInputs)
    assert isinstance(inputs, QwenImageModelInputs)
    assert inputs.ref_seq_len is None  # neither a prefix nor a suffix exists on this family
