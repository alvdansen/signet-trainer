"""Two render knobs added for the Qwen-Image-2512 base test (2026-09-03).

``validation.negative_prompt`` — the 2512 card renders with NO positive suffix and a long anti-AI
negative; without a config path for it, every 2512 cell would render with the Aug-2025 defaults.

``qwen_image.render_output_dir`` — cells are skipped by filename (tag + prompt slug), and the
filename encodes neither base model nor negative prompt nor cfg/steps. Re-rendering the v9 adapters
on 2512 into the default directory would therefore skip every cell as "already rendered". The knob
moves the cells; the band still resolves under ``output_dir``.

The welds are textual on purpose: the arm and the entrypoint's local pre-check must derive the render
root from the SAME expression, or the pre-check guards a directory the render never writes.
"""

from __future__ import annotations

from pathlib import Path

from signet_trainer.config.schema import QwenImageConfig, ValidationConfig

SRC = Path(__file__).resolve().parents[1] / "src" / "signet_trainer"
ROOT_EXPR = "render_output_dir or "


def test_both_knobs_default_to_none_and_accept_a_value() -> None:
    assert ValidationConfig().negative_prompt is None
    assert ValidationConfig(negative_prompt="waxy skin").negative_prompt == "waxy skin"
    assert QwenImageConfig().render_output_dir is None
    assert QwenImageConfig(render_output_dir="bruno_v9_s2_on_2512").render_output_dir == "bruno_v9_s2_on_2512"


def test_the_arm_and_the_entrypoint_derive_the_render_root_from_the_same_expression() -> None:
    fns = (SRC / "modal" / "fns.py").read_text(encoding="utf-8")
    entry = (SRC / "modal" / "entrypoint.py").read_text(encoding="utf-8")
    assert "config.qwen_image.render_output_dir or config.output_dir" in fns
    assert "cfg.qwen_image.render_output_dir or cfg.output_dir" in entry
    assert fns.count(ROOT_EXPR) == 1 and entry.count(ROOT_EXPR) == 1, "one render root per side"


def test_the_arm_passes_the_negative_prompt_through() -> None:
    fns = (SRC / "modal" / "fns.py").read_text(encoding="utf-8")
    assert "negative_prompt=config.validation.negative_prompt" in fns
