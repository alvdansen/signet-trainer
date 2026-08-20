"""Base Qwen-Image (T2I) arch math — the SINGLE home for ``qwen_image`` geometry (family #5).

Import tier: CONFINED — stdlib + ``dataclasses`` only, the ``qwen_edit_geometry`` doctrine. This
module is a THIN layout layer over ``qwen_edit_geometry``: base Qwen-Image and Qwen-Image-Edit-2511
share the same ``QwenImageTransformer2DModel`` (60 blocks, hidden 3072, VAE scale 8, 16 latent
channels, 2x2 pack — METHOD §1), so every arch constant is **imported, re-declared nowhere**
(D-NOHARDCODE, ``qwen_edit_geometry.py:98``). What differs is the LAYOUT: a T2I sample has **no
control block** — the packed image stream is the target image alone, and the attention sequence is
``target rows + prompt rows``.

Why not reuse ``qwen_edit_packed_layout``: it refuses ``control_slots < 1`` by design
(``qwen_edit_geometry.py:329-334``) — a 0-slot family is not a degenerate edit config, it is a
different family, and pricing it through the edit layout would silently accept the edit block's
``control_area_px``/``blank_slot_fill`` vocabulary on a family where those words name nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

# Shared arch constants — imported, never re-declared (the qwen_edit.py:100-104 doctrine).
from signet_trainer.conditioning.qwen_edit_geometry import (
    QWEN_EDIT_FRAMES,
    QWEN_EDIT_PATCH_DIM,
    qwen_edit_rows_of,
)

__all__ = [
    "QWEN_IMAGE_FRAMES",
    "QwenImagePackedLayout",
    "qwen_image_packed_layout",
]

#: F is EXACTLY 1 — base Qwen-Image is an IMAGE family, same law as Edit
#: (``qwen_edit_geometry.py:138-141``). Re-exported under the family's own name so ``qwen_image``
#: call sites do not read as edit-family code; the value is the SAME object, not a copy.
QWEN_IMAGE_FRAMES: int = QWEN_EDIT_FRAMES


@dataclass(frozen=True)
class QwenImagePackedLayout:
    """The packed-sequence breakdown for ONE ``qwen_image`` sample, in the model's own order.

    Packed order (there is no control block — contrast ``QwenEditPackedLayout``)::

        image stream:  [ target image rows ]
        text stream:   [ prompt rows ]        (SEPARATE — dual-stream MMDiT)

    ``n_text`` counts toward ``total`` (the attention budget) but is NOT part of the image
    ``hidden_states`` tensor — the ``qwen_edit_geometry.py:162-168`` distinction, unchanged.
    """

    n_target_image: int
    n_text: int
    total: int

    @property
    def n_image_stream(self) -> int:
        """Rows in the ``hidden_states`` tensor. For T2I this IS the target row count."""
        return self.n_target_image

    def describe(self) -> str:
        """One-liner for the dry-run banner."""
        return (
            f"packed {self.total} rows = target image {self.n_target_image} "
            f"+ text {self.n_text} [image stream {self.n_image_stream} rows x "
            f"{QWEN_EDIT_PATCH_DIM} feat, no control block]"
        )


def qwen_image_packed_layout(
    training_dims: tuple[int, int, int], qwen_image: object
) -> QwenImagePackedLayout:
    """Price ONE ``qwen_image`` sample's packed sequence from the config's own numbers.

    Mirrors ``qwen_edit_packed_layout`` (``qwen_edit_geometry.py:296-352``) with the control block
    deleted. ``qwen_image`` is DUCK-TYPED — read for ``prompt_tokens_estimate`` and nothing else,
    for the same reason the edit layout duck-types its block: schema imports geometry, never the
    reverse, and pydantic stays out of the strictest import tier in the repo.
    """
    width, height, frames = (int(d) for d in training_dims)
    if frames != QWEN_IMAGE_FRAMES:
        raise ValueError(
            f"invalid frame count {frames} for the qwen_image family: base Qwen-Image is an IMAGE "
            f"model and F must be EXACTLY {QWEN_IMAGE_FRAMES}. (LTX's law admits 1 as well — "
            f"(1 - 1) % 8 == 0 — so a wrong F rides the shared pre-screen through and only this "
            f"exact pin stops it; the qwen_edit arm makes the identical point at "
            f"qwen_edit_geometry.py:321-327.)"
        )
    prompt_tokens = int(getattr(qwen_image, "prompt_tokens_estimate"))
    if prompt_tokens < 1:
        raise ValueError(
            f"invalid prompt_tokens_estimate {prompt_tokens}: must be a positive integer."
        )

    n_target_image = qwen_edit_rows_of(width, height)
    return QwenImagePackedLayout(
        n_target_image=n_target_image,
        n_text=prompt_tokens,
        total=n_target_image + prompt_tokens,
    )
