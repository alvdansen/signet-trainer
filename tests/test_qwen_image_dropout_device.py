"""Caption-dropout's random draw lives on the GENERATOR's device — the second Bruno-audit defect.

THE FAILURE THIS PREVENTS (2026-09-03, reproduced on this machine). ``QwenImageStrategy._text`` drew
``torch.rand(1, generator=generator)``: no ``device=``, so the draw allocates on CPU — but
``train/qwen_image_step.py:117-125`` builds the generator on the loop device, which is CUDA on
Modal. Any ``qwen_image.caption_dropout_rate > 0`` therefore raised
``RuntimeError: Expected a 'cpu' device type for generator but found 'cuda'`` at training step 1,
after the 40.9 GiB weight load, under ``modal.Retries(max_retries=10)`` — eleven container lives
and zero steps. The existing strategy tests never saw it because they pin ``device="cpu"`` and
pass ``generator=None``.

This file has no CUDA either. It proves the CONTRACT instead: the draw is issued with
``device=generator.device``, whatever that device is, by handing the strategy a fake generator that
reports a non-CPU device and intercepting ``torch.rand``.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from signet_trainer.conditioning.qwen_edit_packing import qwen_edit_image_rows  # noqa: E402
from signet_trainer.conditioning.qwen_image import QwenImageStrategy  # noqa: E402


def _text(dim: int = 8, pad_to: int = 10, n_tokens: int = 7) -> dict:
    mask = torch.zeros(1, pad_to, dtype=torch.int64)
    mask[:, :n_tokens] = 1
    return {"prompt_embeds": torch.zeros(1, pad_to, dim), "prompt_embeds_mask": mask}


def _strategy(rate: float) -> QwenImageStrategy:
    return QwenImageStrategy(
        pack_fn=qwen_edit_image_rows,
        device="cpu",
        dtype=torch.float32,
        caption_dropout_rate=rate,
        empty_text_conditions=_text(),
    )


class _FakeCudaGenerator:
    """Looks like a torch.Generator bound to a device this box does not have."""

    device = torch.device("cuda", 0)


def _capture_rand(monkeypatch) -> list[dict]:
    calls: list[dict] = []
    real = torch.rand

    def spy(*args, **kwargs):
        calls.append(dict(kwargs))
        kwargs.pop("generator", None)  # the fake generator is not a torch.Generator
        kwargs["device"] = "cpu"  # the real draw must still succeed on this CPU-only box
        return real(*args, **kwargs)

    monkeypatch.setattr(torch, "rand", spy)
    return calls


def test_the_draw_is_issued_on_the_generators_device(monkeypatch) -> None:
    calls = _capture_rand(monkeypatch)
    _strategy(rate=1.0)._text({"qwen_image_conditions": _text()}, 1, _FakeCudaGenerator())
    assert len(calls) == 1, "exactly one draw per step"
    assert calls[0].get("device") == _FakeCudaGenerator.device, (
        "torch.rand must be given device=generator.device; without it the draw allocates on CPU "
        "and a CUDA-bound generator raises at step 1 on the training box"
    )


def test_a_cpu_generator_draws_on_cpu_and_rate_one_always_drops(monkeypatch) -> None:
    calls = _capture_rand(monkeypatch)
    g = torch.Generator().manual_seed(0)
    _, _, dropped = _strategy(rate=1.0)._text({"qwen_image_conditions": _text()}, 1, g)
    assert dropped is True
    assert calls[0].get("device") == g.device


def test_no_generator_draws_on_cpu(monkeypatch) -> None:
    calls = _capture_rand(monkeypatch)
    _strategy(rate=1.0)._text({"qwen_image_conditions": _text()}, 1, None)
    assert calls[0].get("device") == "cpu"


def test_rate_zero_never_draws(monkeypatch) -> None:
    calls = _capture_rand(monkeypatch)
    _, _, dropped = _strategy(rate=0.0)._text({"qwen_image_conditions": _text()}, 1, _FakeCudaGenerator())
    assert calls == [] and dropped is False
