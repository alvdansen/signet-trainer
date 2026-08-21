"""``lora/wan_export.py`` — the PEFT->musubi bridge, verified against the ORACLE artifact itself.

The strongest free check this program owns: the mapping generated from the diffusers vocabulary
must land EXACTLY on the 400 module names the live musubi run wrote into
``wan_reference/wan21_kaboom.safetensors`` — a set-equality against the real artifact header,
no GPU, no spend. If the artifact is absent (another checkout), the header test SKIPS and the
synthetic tests still pin the mapping law.
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from signet_trainer.conditioning.wan import WAN_LORA_TARGET_REGEX  # noqa: E402
from signet_trainer.lora.wan_export import (  # noqa: E402
    WAN_LEAF_MAP,
    convert_peft_to_musubi,
    musubi_key_for,
)

_ORACLE = Path(r"C:/signet-work/wan_reference/wan21_kaboom.safetensors")


def test_the_leaf_map_covers_exactly_the_target_regex_vocabulary():
    import re

    pattern = re.compile(WAN_LORA_TARGET_REGEX)
    for leaf in WAN_LEAF_MAP:
        assert pattern.fullmatch(f"blocks.0.{leaf}"), f"leaf {leaf!r} is not a regex target"
    assert len(WAN_LEAF_MAP) == 10


def test_key_mapping_examples_and_refusal():
    assert musubi_key_for("blocks.7.attn1.to_q") == "lora_unet_blocks_7_self_attn_q"
    assert musubi_key_for("blocks.39.attn2.to_out.0") == "lora_unet_blocks_39_cross_attn_o"
    assert musubi_key_for("blocks.0.ffn.net.0.proj") == "lora_unet_blocks_0_ffn_0"
    assert musubi_key_for("blocks.0.ffn.net.2") == "lora_unet_blocks_0_ffn_2"
    with pytest.raises(ValueError, match="silent drop"):
        musubi_key_for("condition_embedder.time_embedder.linear_1")


def test_convert_produces_the_three_musubi_tensors_per_module():
    peft_state = {
        "base_model.model.blocks.3.attn1.to_q.lora_A.weight": torch.zeros(32, 5120),
        "base_model.model.blocks.3.attn1.to_q.lora_B.weight": torch.zeros(5120, 32),
    }
    out = convert_peft_to_musubi(peft_state, alpha=1.0)
    assert sorted(out) == [
        "lora_unet_blocks_3_self_attn_q.alpha",
        "lora_unet_blocks_3_self_attn_q.lora_down.weight",
        "lora_unet_blocks_3_self_attn_q.lora_up.weight",
    ]
    assert out["lora_unet_blocks_3_self_attn_q.alpha"].item() == 1.0
    assert out["lora_unet_blocks_3_self_attn_q.lora_down.weight"].shape == (32, 5120)


@pytest.mark.skipif(not _ORACLE.is_file(), reason="oracle artifact not on this machine")
def test_the_mapping_is_a_bijection_onto_the_oracle_artifacts_own_module_names():
    """40 blocks x 10 diffusers leaves, mapped, must equal the module-name set the LIVE musubi
    run wrote — read from the artifact header. This is the export contract proven against the
    reference, not against this module's own opinion of itself."""
    from safetensors import safe_open

    with safe_open(str(_ORACLE), "pt") as f:
        oracle_modules = {
            k.rsplit(".", 2)[0] if k.endswith(".weight") else k.rsplit(".", 1)[0]
            for k in f.keys()
        }
    generated = {
        musubi_key_for(f"blocks.{i}.{leaf}") for i in range(40) for leaf in WAN_LEAF_MAP
    }
    assert len(generated) == 400
    assert generated == oracle_modules, (
        f"mapping mismatch: {len(generated - oracle_modules)} generated-not-in-oracle "
        f"(e.g. {sorted(generated - oracle_modules)[:3]}), "
        f"{len(oracle_modules - generated)} oracle-not-generated "
        f"(e.g. {sorted(oracle_modules - generated)[:3]})"
    )
