"""PEFT -> musubi key conversion for native wan adapters (ComfyUI-loadable artifacts).

The native engine trains PEFT over diffusers ``WanTransformer3DModel`` module names; the
ecosystem (ComfyUI, musubi's own loader) speaks musubi's ``lora_unet_*`` vocabulary — the format
the signet wan ORACLE artifact carries. This module is the bridge, and its test verifies the
mapping as a BIJECTION against the oracle's own 400 module names read from the artifact header
(``wan_reference/wan21_kaboom.safetensors``) — a free, local, artifact-grounded check.

Name law (measured both sides — diffusers tiny-config instantiation + musubi ``lora.py:592``,
``lora_wan.py:42-43``): musubi mints ``lora_unet_{original_name.replace('.', '_')}`` where
``original_name`` is ``blocks.{i}.{leaf}`` over its 10 targeted Linears; diffusers carries the
same 10 Linears under its own leaf spellings. The leaf table below IS the correspondence.

Tensor law (musubi ``lora.py:72-95``): per module three tensors —
``{key}.lora_down.weight`` (= PEFT ``lora_A.weight``), ``{key}.lora_up.weight`` (= PEFT
``lora_B.weight``), ``{key}.alpha`` (a 0-dim tensor; musubi scale = alpha / rank).
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "WAN_LEAF_MAP",
    "convert_peft_to_musubi",
    "musubi_key_for",
]

#: diffusers leaf -> musubi leaf, the 10 targeted Linears per block. Ordered as musubi's own
#: WanAttentionBlock declares them (self_attn q,k,v,o; cross_attn q,k,v,o; ffn.0; ffn.2).
WAN_LEAF_MAP: dict[str, str] = {
    "attn1.to_q": "self_attn.q",
    "attn1.to_k": "self_attn.k",
    "attn1.to_v": "self_attn.v",
    "attn1.to_out.0": "self_attn.o",
    "attn2.to_q": "cross_attn.q",
    "attn2.to_k": "cross_attn.k",
    "attn2.to_v": "cross_attn.v",
    "attn2.to_out.0": "cross_attn.o",
    "ffn.net.0.proj": "ffn.0",
    "ffn.net.2": "ffn.2",
}


def musubi_key_for(diffusers_module: str) -> str:
    """``blocks.7.attn2.to_out.0`` -> ``lora_unet_blocks_7_cross_attn_o``.

    Raises on any name outside the adapted set — an unmapped module silently DROPPED from an
    export would ship an adapter that renders differently in ComfyUI than it trained, at a
    perfectly ordinary file size.
    """
    prefix, _, leaf_path = diffusers_module.partition(".")
    block_idx, _, leaf = leaf_path.partition(".")
    if prefix != "blocks" or not block_idx.isdigit() or leaf not in WAN_LEAF_MAP:
        raise ValueError(
            f"module {diffusers_module!r} is not one of the 10 adapted Linears per wan block "
            f"(blocks.N.{{{', '.join(sorted(WAN_LEAF_MAP))}}}) — refusing a silent drop from "
            f"the export."
        )
    musubi_name = f"blocks.{block_idx}.{WAN_LEAF_MAP[leaf]}"
    return "lora_unet_" + musubi_name.replace(".", "_")


def convert_peft_to_musubi(peft_state: dict[str, Any], *, alpha: float) -> dict[str, Any]:
    """Convert a PEFT wan adapter state dict to musubi's on-disk vocabulary.

    PEFT keys look like ``base_model.model.blocks.7.attn1.to_q.lora_A.weight`` (prefix depth
    varies by wrapper); the module path is recovered as everything between the last known
    container root (``blocks.``) and the ``.lora_A/.lora_B`` marker. ``alpha`` is stamped per
    module as a 0-dim tensor, musubi-style — the artifact carries it so a loader never guesses
    the scale.
    """
    import torch  # noqa: PLC0415 — keep module import CONFINED

    out: dict[str, Any] = {}
    seen_modules: set[str] = set()
    for key, tensor in peft_state.items():
        if ".lora_A." in key:
            marker, musubi_leaf = ".lora_A.", ".lora_down.weight"
        elif ".lora_B." in key:
            marker, musubi_leaf = ".lora_B.", ".lora_up.weight"
        else:
            continue  # embedding/bias/etc. — nothing musubi's vocabulary carries
        module_path = key.split(marker, 1)[0]
        blocks_at = module_path.find("blocks.")
        if blocks_at < 0:
            raise ValueError(
                f"PEFT key {key!r} carries no 'blocks.' module path — not a wan adapter tensor."
            )
        module_path = module_path[blocks_at:]
        musubi_key = musubi_key_for(module_path)
        out[musubi_key + musubi_leaf] = tensor
        seen_modules.add(musubi_key)
    for module in sorted(seen_modules):
        out[module + ".alpha"] = torch.tensor(float(alpha))
    return out
