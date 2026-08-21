"""Native wan component loaders + the pre-spend arch gate (family ``wan``, engine ``native``).

Loads the diffusers components of a Wan2.1-T2V-14B-Diffusers snapshot laid out under
WEIGHTS_DIR as component DIRECTORIES (``<root>/transformer``, ``<root>/vae``,
``<root>/text_encoder``, ``<root>/tokenizer``) — the same layout discipline as the qwen
families. All heavy imports are function-local (container tier).

THE ARCH GATE: before any sustained spend, the loaded transformer must MEASURE as the model the
whole native port was transcribed against — 40 blocks x 10 targeted Linears = 400 adapter
modules (the wan oracle artifact's own count, bijection-proven in tests/test_wan_export.py), on
the t2v-14B geometry (dim 5120, ffn 13824, text_dim 4096). A wrong checkpoint here would train a
structurally wrong adapter at a perfectly ordinary loss.
"""

from __future__ import annotations

import re
from typing import Any

from signet_trainer.config.validators import WAN_LORA_TARGET_REGEX

__all__ = [
    "EXPECTED_WAN_BLOCKS",
    "EXPECTED_WAN_DIM",
    "EXPECTED_WAN_FFN_DIM",
    "EXPECTED_WAN_TARGET_MODULES",
    "EXPECTED_WAN_TEXT_DIM",
    "load_wan_text_encoder",
    "load_wan_tokenizer",
    "load_wan_transformer",
    "load_wan_vae",
    "run_wan_arch_gate",
]

#: t2v-14B geometry — ``wan/configs/wan_t2v_14B.py`` at the oracle pin; the diffusers snapshot's
#: transformer config must agree.
EXPECTED_WAN_BLOCKS: int = 40
EXPECTED_WAN_DIM: int = 5120
EXPECTED_WAN_FFN_DIM: int = 13824
EXPECTED_WAN_TEXT_DIM: int = 4096
#: 40 blocks x 10 Linears — the oracle artifact's own module count.
EXPECTED_WAN_TARGET_MODULES: int = 400


def load_wan_transformer(path: str, *, device: str, dtype: Any = None) -> Any:
    import torch  # noqa: PLC0415
    from diffusers import WanTransformer3DModel  # noqa: PLC0415

    model = WanTransformer3DModel.from_pretrained(
        path, torch_dtype=dtype or torch.bfloat16
    )
    return model.to(device)


def load_wan_vae(path: str, *, device: str, dtype: Any = None) -> Any:
    import torch  # noqa: PLC0415
    from diffusers import AutoencoderKLWan  # noqa: PLC0415

    vae = AutoencoderKLWan.from_pretrained(path, torch_dtype=dtype or torch.bfloat16)
    return vae.to(device)


def load_wan_text_encoder(path: str, *, device: str, dtype: Any = None) -> Any:
    import torch  # noqa: PLC0415
    from transformers import UMT5EncoderModel  # noqa: PLC0415

    encoder = UMT5EncoderModel.from_pretrained(path, torch_dtype=dtype or torch.bfloat16)
    return encoder.to(device)


def load_wan_tokenizer(pipeline_root: str) -> Any:
    from transformers import AutoTokenizer  # noqa: PLC0415

    return AutoTokenizer.from_pretrained(f"{pipeline_root}/tokenizer")


def run_wan_arch_gate(transformer: Any) -> str:
    """Measure the loaded transformer against the transcription's own numbers; return the gate
    line, or raise BEFORE any training spend."""
    import torch.nn as nn  # noqa: PLC0415

    cfg = transformer.config
    dim = int(cfg.num_attention_heads) * int(cfg.attention_head_dim)
    problems: list[str] = []
    if int(cfg.num_layers) != EXPECTED_WAN_BLOCKS:
        problems.append(f"num_layers {cfg.num_layers} != {EXPECTED_WAN_BLOCKS}")
    if dim != EXPECTED_WAN_DIM:
        problems.append(f"hidden dim {dim} != {EXPECTED_WAN_DIM}")
    if int(cfg.ffn_dim) != EXPECTED_WAN_FFN_DIM:
        problems.append(f"ffn_dim {cfg.ffn_dim} != {EXPECTED_WAN_FFN_DIM}")
    if int(cfg.text_dim) != EXPECTED_WAN_TEXT_DIM:
        problems.append(f"text_dim {cfg.text_dim} != {EXPECTED_WAN_TEXT_DIM}")
    pattern = re.compile(WAN_LORA_TARGET_REGEX)
    n_targets = sum(
        1
        for name, mod in transformer.named_modules()
        if isinstance(mod, nn.Linear) and pattern.fullmatch(name)
    )
    if n_targets != EXPECTED_WAN_TARGET_MODULES:
        problems.append(
            f"target regex matches {n_targets} Linears != {EXPECTED_WAN_TARGET_MODULES} "
            f"(the oracle artifact's own module count)"
        )
    if problems:
        raise RuntimeError(
            "[wan_arch_gate] the loaded transformer is NOT the t2v-14B this port was "
            "transcribed against: " + "; ".join(problems) + ". Training would produce a "
            "structurally wrong adapter at an ordinary loss — refusing before the spend."
        )
    return (
        f"[wan_arch_gate] PASSED — {EXPECTED_WAN_BLOCKS} blocks, dim {EXPECTED_WAN_DIM}, "
        f"ffn {EXPECTED_WAN_FFN_DIM}, text_dim {EXPECTED_WAN_TEXT_DIM}, "
        f"{n_targets} adapter targets (oracle count)."
    )
