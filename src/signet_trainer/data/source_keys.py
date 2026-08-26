"""The precomputed source dir-name -> ``PrecomputedDataset`` output-key registry. One table.

``modal/fns.py`` held this because the Modal stages were the only readers. It is not Modal's: it is
the contract between what a pre-encode WRITES on disk and the batch keys a strategy READS, which is
exactly as true of a local run. ``local/qwen_edit.py`` hands it to the same training body the Modal
stage hands it to, and ``modal/fns.py`` cannot be imported without the Modal SDK.

It lives here rather than beside its consumer in ``data/precomputed.py`` for one reason: that module
imports ``torch`` at scope, and ``modal/fns.py`` keeps every heavy import function-local so building
the Modal app graph stays cheap. A registry of strings must not be the thing that drags torch into
an import closure. ``data/precomputed.py``'s own docstring documents the same mapping in prose.

``modal/fns.py`` imports it back as ``_PRECOMPUTED_SOURCE_OUTPUT_KEYS``, the name its call sites and
their structural tests already use.
"""

from __future__ import annotations


# IC-LoRA 3-source dataset map (07-09 / Pitfall 3): the canonical precomputed source dir-name ->
# PrecomputedDataset output-key mapping the ICLoraStrategy consumes. Keyed to the dir names the
# strategy declares via ``get_data_sources()`` (["latents", "conditions", "reference_latents"]); the
# output keys are exactly the batch keys ``ICLoraStrategy.prepare_training_inputs`` reads
# (latent_conditions / text_conditions / ref_latent_conditions). Mirrors the map documented in
# data/precomputed.py (the third ``reference_latents`` source pairs by rel path with NO code change).
PRECOMPUTED_SOURCE_OUTPUT_KEYS: dict[str, str] = {
    "latents": "latent_conditions",
    "conditions": "text_conditions",
    "reference_latents": "ref_latent_conditions",
    # Inpaint (Phase 9, GATE-SPEC rev 2): the signet-native mask-encode source (data/mask_encode.py).
    # The dir name "video_masks" deliberately contains NO "latent" substring, so PrecomputedDataset's
    # ``"latent" in dir_name`` branch never fires — the bare float32 [F_lat, H_lat, W_lat] {0,1}
    # mask tensors pass through UN-normalized (they are not VAE latents; tests/test_mask_encode.py
    # carries the regression proof). The output key mirrors the reference_latents ->
    # ref_latent_conditions pattern and is the primary key conditioning/inpaint.py::_MASK_BATCH_KEYS
    # reads.
    "video_masks": "video_mask_conditions",
    # Audio-to-video (Phase 9, GATE-SPEC rev 2 item 4): the frozen driving-audio latents the upstream
    # ``process_dataset`` emits under ``audio_latents/`` when ``with_audio=True``. Registered as an
    # extra multi-source exactly like ``reference_latents`` / ``video_masks`` (paired by rel path).
    # ``audio_latents`` CONTAINS the "latent" substring but is deliberately NOT in
    # PrecomputedDataset's ``_VIDEO_LATENT_SOURCE_DIRS`` allowlist, so its AUDIO-VAE latents are NOT
    # normalized through the video ``_normalize_video_latents`` einops path (the a2v loader trap the
    # allowlist fixes). The output key mirrors the reference_latents -> ref_latent_conditions pattern
    # and is the key ``conditioning/a2v.py::_AUDIO_BATCH_KEYS`` reads.
    "audio_latents": "audio_latent_conditions",
    # ── MiniMax-H3 Ref2VA (Phase 10, H3-03) — the four ``h3_``-prefixed sources ``h3_preprocess``
    # writes (dir names committed as convention by plan 10-04, produced by prep/h3_encode.py).
    # The ``h3_`` prefix is the whole point: the five LTX entries above stay byte-identical, and an
    # H3 cache can never be paired into an LTX run (nor the reverse) by a dir-name collision.
    # Exactly two of them — h3_latents + h3_reference_latents — are in PrecomputedDataset's
    # ``_VIDEO_LATENT_SOURCE_DIRS`` allowlist, because only those two carry the
    # ``{"latents": [C=24, F, H, W], "num_frames", "height", "width"}`` video-VAE payload. The other
    # two deliberately are not: ``h3_conditions`` holds Qwen3-VL TEXT embeddings with no "latents"
    # key, and ``h3_audio_latents`` is the substring trap again (it CONTAINS "latent" but carries
    # AUDIO-VAE latents). The output keys mirror the reference_latents -> ref_latent_conditions
    # pattern, ``h3_``-prefixed for the same non-collision reason.
    "h3_latents": "h3_latent_conditions",
    "h3_conditions": "h3_text_conditions",
    "h3_reference_latents": "h3_ref_latent_conditions",
    "h3_audio_latents": "h3_audio_latent_conditions",
    # ── Qwen-Image-Edit-2511 (Phase 11, family #3) — the three ``qwen_edit_``-prefixed sources
    # ``qwen_edit_preprocess`` writes. Dir names are IMPORTED-BY-CONVENTION from the two modules that
    # already declare them and agree at import time (``conditioning/qwen_edit.QWEN_EDIT_DATA_SOURCES``
    # for the reader, ``prep/qwen_edit_encode.QWEN_EDIT_*_DIR`` for the writer); the output keys are
    # exactly ``conditioning/qwen_edit.QWEN_EDIT_{TARGET,TEXT,CONTROL}_BATCH_KEYS[0]``, which is what
    # ``QwenEditStrategy`` looks up FIRST. They are restated here as literals for the same reason the
    # H3 four are: this dict is read by ``tests/test_h3_preprocess_wiring.py`` via AST WITHOUT
    # importing the module, so a computed comprehension would make it unreadable to the guard.
    #
    # ⚠ NONE of the three is in ``data/precomputed.py``'s ``_VIDEO_LATENT_SOURCE_DIRS`` allowlist, and
    # that is not an oversight — ``prep/qwen_edit_encode.qwen_edit_allowlist_gap()`` is the named
    # symbol that documents it. Two of them (``qwen_edit_latents`` / ``qwen_edit_control_latents``)
    # DO carry the ``{"latents": [C, F=1, H, W], num_frames, height, width}`` payload the allowlist
    # is for, so allowlisting them would be correct; it is also currently INERT, because the only
    # thing ``_normalize_video_latents`` does is convert LEGACY patchified ``[seq_len, C]`` caches
    # and this writer never produces one. ``qwen_edit_conditions`` carries Qwen2.5-VL text embeddings
    # with no ``"latents"`` key and must NEVER be allowlisted — the ``h3_conditions`` trap exactly.
    "qwen_edit_latents": "qwen_edit_latent_conditions",
    "qwen_edit_conditions": "qwen_edit_text_conditions",
    "qwen_edit_control_latents": "qwen_edit_control_latent_conditions",
}
