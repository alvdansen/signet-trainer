"""The ONE base-Qwen-Image (T2I) render call — the ``qwen_edit_pipeline`` sibling, family #5.

Why this lives here rather than inline in ``modal/fns.py``: D-9-DEDUP, enforced by
``tests/test_qwen_edit_sampler.py::test_the_generate_call_sites_are_one_per_family``. That weld
caught the T2I invocation transcribed into the Modal dispatcher, and the transcription had already
drifted in two ways that produce a PLAUSIBLE IMAGE rather than an exception:

  1. it seeded ``torch.Generator("cpu")`` against a CUDA execution device, which takes a different
     draw path than a device generator (measured, ``qwen_edit_generator``'s docstring);
  2. it ran no adapter interlock, so ``adapter=True`` on a transformer that was never PEFT-wrapped
     would render the BASE model into the checkpoint columns — a grid that reads as a perfectly
     converged adapter that changed nothing, or as a dead one.

Both are the exact class of failure the Edit module's gates exist for. The rule was right; this
file is the fix. One render call per family, each beside its pipeline, none in dispatch code.

WHAT THIS MODULE DELIBERATELY DOES NOT DO — the scheduler refusal.
``qwen_edit_generate`` refuses to draw a sigma unless the scheduler is the static §8 one. This
module REPORTS the scheduler instead. That is not laxity: base Qwen-Image SHIPS a
dynamic-shifting scheduler (mu resolved from sequence length at call time), so pinning it static
would be this trainer overriding how these weights are sampled everywhere else — including by the
ai-toolkit runs whose output the band is read against. Every cell of one band shares one geometry,
so mu is constant across the grid and the base-vs-adapter comparison, the only thing §8 asks of a
render, stays valid. A scheduler that is not a flow-match Euler at all IS refused: that is a swap,
not a default.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from signet_trainer.models.qwen_edit_pipeline import (
    qwen_edit_generator,
    qwen_edit_render_context,
)

logger = logging.getLogger(__name__)

__all__ = [
    "QWEN_IMAGE_REFUSED_RENDER_KWARGS",
    "QWEN_IMAGE_RENDER_NEGATIVE_PROMPT",
    "QWEN_IMAGE_RENDER_STEPS",
    "QWEN_IMAGE_RENDER_TRUE_CFG",
    "qwen_image_generate",
]

#: Steps for a band cell. A band is read for base-vs-adapter DIVERGENCE, not for final quality, so
#: this is the cheapest count that still resolves identity and skin detail at full training size.
QWEN_IMAGE_RENDER_STEPS: int = 25

#: True-CFG for T2I. Same gating as Edit: the pipeline enables the negative branch only on
#: ``true_cfg_scale > 1 and has_neg_prompt``, so this value and the negative prompt are ONE switch.
QWEN_IMAGE_RENDER_TRUE_CFG: float = 4.0

#: Qwen-Image's own shipped default. A single space, not the empty string, and not None — either of
#: those turns the negative branch off and silently disables true-CFG.
QWEN_IMAGE_RENDER_NEGATIVE_PROMPT: str = " "

#: Kwargs refused by name, each with the reason a caller would have reached for it.
QWEN_IMAGE_REFUSED_RENDER_KWARGS: dict[str, str] = {
    "control_images": (
        "base Qwen-Image is text-to-image and has no control slot; a caller passing controls wants "
        "the qwen_edit family, whose render is qwen_edit_generate"
    ),
    "image": "same as control_images — T2I takes no image input",
    "guidance_scale": (
        "the distilled-guidance embedding, NOT classifier-free guidance; setting it while "
        "true_cfg_scale stays at its default produces a render that ignores the negative prompt"
    ),
}


def qwen_image_generate(
    *,
    pipeline: Any,
    prompt: str,
    out_path: Any,
    seed: int,
    width: int,
    height: int,
    negative_prompt: str | None = None,
    steps: int | None = None,
    true_cfg: float | None = None,
    adapter: bool = True,
    jpeg_quality: int = 96,
    **refused: Any,
) -> str:
    """Render ONE band cell — one prompt, one adapter state. Modal-side.

    Returns the path written, as a string. Raises rather than writing a partial or empty file: the
    band's resume logic reads PRESENCE, so a zero-byte image would mark a failed render as done and
    ship the grid with a hole in it.
    """
    if refused:
        named = ", ".join(
            f"{key}=... ({QWEN_IMAGE_REFUSED_RENDER_KWARGS[key]})"
            if key in QWEN_IMAGE_REFUSED_RENDER_KWARGS
            else f"{key}=... (not a parameter of this render path)"
            for key in sorted(refused)
        )
        raise TypeError(f"[qwen_image] the render refuses: {named}")

    if not str(prompt).strip():
        raise ValueError(
            "[qwen_image] empty prompt. A band cell is read against its neighbours, so a blank cell "
            "is not a render with less text — it is a cell that cannot be read."
        )

    resolved_steps = int(QWEN_IMAGE_RENDER_STEPS if steps is None else steps)
    resolved_cfg = float(QWEN_IMAGE_RENDER_TRUE_CFG if true_cfg is None else true_cfg)
    resolved_negative = (
        QWEN_IMAGE_RENDER_NEGATIVE_PROMPT if negative_prompt is None else negative_prompt
    )

    if resolved_steps < 1:
        raise ValueError(f"[qwen_image] steps must be >= 1, got {resolved_steps}.")
    if resolved_cfg <= 1.0:
        raise ValueError(
            f"[qwen_image] true_cfg is {resolved_cfg}, which DISABLES classifier-free guidance: the "
            "pipeline gates the negative branch on `true_cfg_scale > 1 and has_neg_prompt`. With it "
            "off the negative encode never runs and the render comes out muddy — the failure that "
            "reads as a bad adapter when it is a bad render."
        )
    if resolved_negative is None:
        raise ValueError(
            "[qwen_image] negative_prompt is None, which turns true-CFG off regardless of true_cfg "
            "(has_neg_prompt). Pass a string; the shipped default is a single space."
        )

    # THE GATE. Not the Edit module's static-shift refusal (see the module docstring): what is
    # refused here is a scheduler SWAP, which changes the sampler under a grid that is supposed to
    # differ only in the adapter.
    scheduler = getattr(pipeline, "scheduler", None)
    scheduler_name = type(scheduler).__name__ if scheduler is not None else "None"
    if "FlowMatch" not in scheduler_name:
        raise RuntimeError(
            f"[qwen_image] the attached scheduler is {scheduler_name!r}, not a flow-match Euler. "
            "Qwen-Image is a flow-match model; another scheduler integrates a different ODE and "
            "produces a plausible image that cannot be compared to any other cell in the band."
        )
    logger.info(
        "[qwen_image] scheduler %s (dynamic=%s) — reported, not pinned",
        scheduler_name,
        getattr(getattr(scheduler, "config", None), "use_dynamic_shifting", "?"),
    )

    generator, device = qwen_edit_generator(pipeline, seed)
    logger.info("[qwen_image] seed %s on %s (adapter=%s)", seed, device, adapter)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with qwen_edit_render_context(pipeline, adapter=adapter):
        result = pipeline(
            prompt=str(prompt),
            negative_prompt=str(resolved_negative),
            true_cfg_scale=resolved_cfg,  # NEVER guidance_scale — see the refusal table above
            height=int(height),
            width=int(width),
            num_inference_steps=resolved_steps,
            generator=generator,
            output_type="pil",
        )

    images = list(getattr(result, "images", None) or [])
    if not images:
        raise RuntimeError(
            f"[qwen_image] the pipeline returned no images for {out.name!r} (adapter={adapter}, "
            f"seed={seed}). Nothing is written rather than an empty file: a MISSING cell is what "
            "the resume check needs to see in order to re-render it."
        )

    if out.suffix.lower() in {".jpg", ".jpeg"}:
        images[0].convert("RGB").save(out, quality=jpeg_quality)
    else:
        images[0].save(out)

    if not out.exists() or out.stat().st_size == 0:
        raise RuntimeError(
            f"[qwen_image] wrote a zero-byte image at {out}. Refused rather than returned: the "
            "resume check reads PRESENCE, so an empty file marks a failed render as done and the "
            "band ships a hole."
        )
    return str(out)
