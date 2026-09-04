"""SignetConfig — the composing (not subclassing) Pydantic v2 run-config schema (CONF-01, D-04/D-05).

signet carries LTX fields as plain DATA + signet-owned blocks. It deliberately does NOT
instantiate the native ``ltx_trainer.config.LtxTrainerConfig`` locally — that class's
``model_path`` / ``images`` / ``reference_videos`` validators call ``Path(...).exists()``
at load time (RESEARCH.md Pitfall 1), which would break the Windows/zero-GPU dry-run.
The real ``LtxTrainerConfig`` is hydrated Modal-side at run time (Phase 2+), where the
weights actually exist on the mounted Volume.

Field NAMES mirror the native ``LtxTrainerConfig`` where signet carries them as data, so
Phase 2 can build the real object Modal-side without renaming.

CRITICAL — Anti-Pattern 6 / Pitfall 1/4:
    This module imports ONLY pydantic + the signet validators (stdlib + the shared seq-len
    helper). It MUST NOT import ``modal``, ``ltx_core``, or ``ltx_trainer``, and MUST NOT
    touch the filesystem during validation.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# The multi-source vocabulary. IMPORTED, never redeclared — ``SourceSpec`` has exactly one home
# (``tests/test_multisource_verifier_gaps.py::test_source_spec_is_declared_exactly_once`` pins it),
# and both the manifest layer here and the runner translator read it from there. The module is
# pydantic + stdlib only, so this adds nothing to the import closure.
from signet_trainer.config.sources import (
    MUSUBI_RESOLUTION_STEP,
    ExtractionMode,
    SourceSpec,
    check_cache_collisions,
    check_duplicate_ids,
)
from signet_trainer.config.validators import (
    H3_A100_80GB_USABLE_GIB,
    H3_CAMPAIGN_ASPECT,
    H3_CANVAS_MULTIPLE,
    H3_DEFAULT_MODAL_GPU,
    H3_LORA_TARGET_REGEX,
    H3_MIB_PER_PACKED_ROW,
    H3_NOMINAL_PROMPT_TOKENS,
    H3_PHASE10_REFERENCE_SHORT_EDGE,
    H3_PHASE10_REFERENCES_PER_SAMPLE,
    H3_RESIDENT_GIB_RANK64,
    H3_VISUAL_CONDITION_PIN,
    QWEN_EDIT_CONDITION_IMAGE_SIZE,
    QWEN_EDIT_LORA_TARGET_REGEX,
    WAN_LORA_TARGET_REGEX,
    QWEN_EDIT_MAX_CONTROL_SLOTS,
    QWEN_EDIT_VAE_IMAGE_SIZE,
    assert_h3_frame_count_is_renderable,
    h3_aligned_num_frames,
    h3_packed_seq_len,
    h3_renderable_frame_bounds,
    max_packed_rows_for_budget,
    normalize_h3_modal_gpu,
    qwen_edit_packed_layout,
    qwen_image_packed_layout,
    resolve_canvas_size,
    validate_a2v_lora_targets,
    validate_batch_size,
    validate_conditioning_items,
    validate_conditioning_mode,
    validate_h3_frames,
    validate_h3_gpu_budget_coherence,
    validate_h3_gpu_rate_coherence,
    validate_h3_reference_budget,
    validate_h3_resolution_bucket,
    validate_h3_resolution_buckets,
    validate_h3_seq_len_budget,
    validate_height,
    validate_inpaint_dims,
    validate_inpaint_resolution_buckets,
    validate_qwen_edit_frames,
    validate_qwen_edit_lora_coverage,
    validate_qwen_edit_rank_alpha_lock,
    validate_qwen_edit_resolution_buckets,
    validate_qwen_edit_row_budget,
    validate_qwen_image_frames,
    validate_qwen_image_resolution_buckets,
    validate_resolution_buckets,
    validate_training_dims,
    validate_volume_relative_path,
    validate_wan_training_dims,
    validate_width,
)
from signet_trainer.data.multisource import NATIVE_FAMILIES

# The LTX-2.3 LoRA target set, preserved as a module constant so the value survives
# ``LoraConfig.target_modules`` becoming an OPTIONAL override (Phase 10, H3-02). attn1 + attn2 +
# ff.net, full module paths; mirrors ``lora/peft.py::P1_FF_LORA_TARGETS``.
#
# SCAFFOLD-BUG FIX (kept): the old attn-only default silently under-fit identity capacity
# (HANDOFF.md:19 — exactly the mistake that corrupted the prior project's likeness). ``ff.net`` is
# ~2/3 of block params and is where identity is encoded, so it MUST stay targeted.
LTX_DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "attn1.to_q",
    "attn1.to_k",
    "attn1.to_v",
    "attn1.to_out.0",
    "attn2.to_q",
    "attn2.to_k",
    "attn2.to_v",
    "attn2.to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
)

# Which model FAMILIES each family-only ``ModelConfig`` ID is legal under (the lean field-split, per
# field rather than per block). Set one of these under a family that is not in its allowlist and the
# value would be SILENTLY IGNORED — the same class of defect the h3/qwen_edit block reverse guards
# kill, so it dies at config load the same way.
#
# ⚠ Why this replaced a flat ``("vae_id", "audio_vae_id")`` H3-only tuple: Qwen-Image-Edit needs a
# ``vae_id`` too (``qwen_image_vae.safetensors``), so "not h3 -> reject vae_id" became wrong the
# moment family #3 landed. Getting this wrong in the PERMISSIVE direction (widening to every family
# rather than to a named set) would silently hand LTX a no-op knob back, which is why this is an
# allowlist per field and not a family check per call site.
#
# Closed for free on the way past: ``pipeline_root_id`` was never in the old tuple at all, so an LTX
# config could set it with no error and no consumer (``modal/fns.py:4432`` reads it only on the h3
# sample path).
_FAMILY_ONLY_MODEL_IDS: dict[str, frozenset[str]] = {
    # wan added 2026-08-10, by the same rule qwen_edit was: the field now has a consumer on this
    # family. musubi takes the Wan 2.1 VAE as its own ``--vae`` argument
    # (runners/wan_musubi.WAN_COMPONENT_CONFIG_FIELDS), so a `family: wan` config MUST be able to
    # name it — and until now setting it failed at config load with "that ID is only read under
    # family {'h3','qwen_edit'} and would be silently ignored here", which was correct only while
    # the field had no consumer here.
    "vae_id": frozenset({"h3", "qwen_edit", "qwen_image", "wan"}),
    "audio_vae_id": frozenset({"h3"}),
    # The second text-side encoder, and the reason it is fenced rather than free: no other family
    # reads --clip, and an unfenced knob is one a config can set while nothing consumes it.
    "clip_id": frozenset({"wan"}),
    # qwen_edit added 2026-08-08: the field now has a consumer on this family, which is the exact
    # condition the comment above records for inclusion. The Qwen2.5-VL PROCESSOR is a pipeline-root
    # component — a Qwen-Image-Edit-2511 snapshot puts preprocessor_config.json in `processor/`,
    # NOT in `text_encoder/` — so composing its path from text_encoder_id raises
    # "Can't load image processor for .../text_encoder". Measured on a live A100 run.
    # wan added with the NATIVE engine (W5): the umT5 TOKENIZER is a pipeline-root component of
    # a Wan2.1 diffusers snapshot (<root>/tokenizer/), same reasoning as qwen_edit's processor.
    "pipeline_root_id": frozenset({"h3", "qwen_edit", "qwen_image", "wan"}),
}


#: The ``DataConfig`` fields that render into musubi's ``[general]`` table and are read ONLY on
#: ``model.family == "wan"``. Named once so the reverse guard and the renderer's kwargs cannot drift
#: apart; ``sources`` is NOT in here because it is guarded separately — honoured by the wan
#: RUNNER and, on native families, by the train-stage mixture (data/multisource).
_MUSUBI_GENERAL_FIELDS: tuple[str, ...] = (
    "caption_extension",
    "enable_bucket",
    "bucket_no_upscale",
)


class _Base(BaseModel):
    """Base with ``extra="forbid"`` so a malformed/hand-edited YAML is rejected (T-01-CF1)."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------------------------------
# LTX field blocks — carried as DATA (NOT a constructed LtxTrainerConfig). Names mirror the native
# config so Phase 2 hydrates the real object Modal-side without renaming.
# --------------------------------------------------------------------------------------------------


class DataConfig(_Base):
    """Mirrors native ``DataConfig`` (the only native sub-config without a default factory).

    MULTI-SOURCE (slice A). ``sources`` is an OPTIONAL SIBLING, never a re-expression of the flat
    single-source form, and ``None`` is its default. That shape is the whole additive guarantee: the
    byte-identical path for the 18 pre-existing configs is the ABSENCE of the key, not a
    one-element list that happens to render the same — an absent key cannot regress, and a
    re-expressed one can. ``sources`` is honoured by ``model.family: wan`` (the musubi runner)
    and, on native families, by the TRAIN-stage mixture
    (``data/multisource.resolve_train_corpus``) — where the native arm of
    ``SignetConfig._cross_field_checks`` admits only what that consumer honours end-to-end
    (kind: image; the video vocabulary is preprocess-stage and refused with the boundary named).
    """

    preprocessed_data_root: str = Field(
        ...,
        description="Path to the preprocessed-latents root. A STRING here — NOT FS-validated "
        "locally; existence is checked Modal-side where the Volume is mounted (Pitfall 1). ⚠ ONE "
        "FIELD, TWO ROLES: with `sources` absent it keeps its ordinary meaning unchanged; with "
        "`sources` set it is additionally the cache PARENT under which any source that names no "
        "cache_root mints <preprocessed_data_root>/cache/<id> (SourceSpec.resolve_cache_root).",
    )
    # ---- The musubi ``[general]`` table. Three fields, all defaulted to the values
    # ``runners/musubi_toml.render_musubi_toml`` already defaults to, so a wan config that omits
    # them renders the file it would have rendered by naming them. They are read ONLY on
    # ``family: wan``; a non-default value under any other family is refused by the reverse guard in
    # ``SignetConfig._cross_field_checks`` (lean field-split — no silently-ignored config).
    caption_extension: str = Field(
        default=".txt",
        description="[wan] Caption suffix, rendered into the musubi [general] table. musubi appends "
        "it to the media stem verbatim, so it must start with '.'. Per-source overrides live on "
        "SourceSpec.caption_extension.",
    )
    enable_bucket: bool = Field(
        default=True,
        description="[wan] musubi [general] aspect-ratio bucketing. Read only on family 'wan'.",
    )
    bucket_no_upscale: bool = Field(
        default=True,
        description="[wan] musubi [general]: never upscale into a bucket, so nothing is invented "
        "from pixels the source does not have. Read only on family 'wan'. ⚠ NOTE the renderer and "
        "the PARSER disagree on this default upstream (render_musubi_toml defaults True, "
        "parse_musubi_toml reads musubi's own False); signet's schema follows the RENDERER, since "
        "this field's job is to be written.",
    )
    sources: list[SourceSpec] | None = Field(
        default=None,
        description="The training set as a LIST of (corpus, geometry, sampling policy, repeat "
        "weight, cache identity) tuples — the resolution-vs-temporal-extent trade inside one run. "
        "None (the default) means 'behave exactly as today' and is what every pre-existing config "
        "carries. On family wan the musubi runner renders it as [[datasets]]; on native families "
        "the train stage mixes per-source caches (data/multisource.resolve_train_corpus; "
        "kind: image only until the preprocess arms encode per source).",
    )
    # D-8-PREPROC — the metadata.jsonl the gated `--mode preprocess` arm encodes. A STRING carried
    # as DATA (read Modal-side by fns.preprocess, NOT FS-checked here — Pitfall 1). Defaulted to the
    # Phase-2 fresh set (matching fns.preprocess's own default) so existing train/sample configs that
    # never set it still load unchanged.
    metadata_path: str = Field(
        # #20: the prior default here was "dataset/fresh/metadata.jsonl" — RELATIVE — while the
        # comment claimed it matched fns.preprocess's own default, which is
        # str(DATASET_DIR / "fresh" / "metadata.jsonl") == "/dataset/fresh/metadata.jsonl" —
        # ABSOLUTE (DATASET_DIR = Path("/dataset")). The LTX arm forwards this string RAW
        # (modal/entrypoint.py -> fns.py dataset_file=metadata_path); the H3 arm explicitly
        # NORMALIZES a relative value under DATASET_DIR (modal/fns.py:4548) precisely because a
        # bare relative string is ambiguous. Spelling the default absolute here removes that
        # ambiguity on the LTX leg too, and now genuinely matches fns.preprocess byte-for-byte.
        default="/dataset/fresh/metadata.jsonl",
        description="metadata.jsonl to encode via `--mode preprocess`; read Modal-side, not "
        "FS-checked here (Pitfall 1). Matches fns.preprocess's OWN default exactly "
        "(str(DATASET_DIR / 'fresh' / 'metadata.jsonl'); backward-compat, unchanged behaviour).",
    )
    num_dataloader_workers: int = Field(default=2, ge=0)
    batch_size: int = Field(
        default=1,
        description="Single-bucket; must be 1 (multi-bucket has per-sample shapes).",
    )
    resolution_buckets: list[str] = Field(
        # D-05: the full multi-bucket set 768x352x{25,49,81} from day one (no minimal-first
        # subset). WxHxF CLI strings — parsed Modal-side via parse_resolution_buckets() to
        # (F, H, W) tuples. WR-04: the STRINGS are now shape-validated HERE at config load
        # (W%32 / H%32 / (F-1)%8), not just carried as opaque DATA — a malformed/mis-ordered
        # bucket must die pre-approval, before any metered container.
        default_factory=lambda: ["768x352x25", "768x352x49", "768x352x81"],
        description="WxHxF bucket strings (enochiatron set); shape-validated at load (WR-04), "
        "parsed Modal-side to (F,H,W).",
    )
    # #21 finding 1 — OPT-IN. ``PrecomputedDataset`` silently drops any primary-source file lacking
    # a match in every other configured source (a partial ic_lora/reference/mask re-encode against a
    # non-wiped output_dir, or a manual `modal volume put`), with the drop reported only through a
    # `logger` line the package configures no handler for. Default False MUST NOT change: a legacy
    # cache root with an operator's deliberate held-out set, or an in-progress re-encode, trains
    # correctly today on the partial pairing — flipping this on by default would turn every one of
    # those into a hard failure. An operator who wants the gated-run refusal opts in explicitly.
    strict_precomputed_pairing: bool = Field(
        default=False,
        description="Refuse (raise) at PrecomputedDataset construction if ANY sample was dropped "
        "for lacking a match in every configured source (skipped > 0) — the valid_count == 0 case "
        "is ALWAYS fatal regardless of this flag. Default False (today's behavior, unchanged); set "
        "True to make a gated Modal run refuse a silently-shrunken corpus instead of training on it.",
    )
    # #35 step 3 — ONE operator-visible re-encode knob, threaded end-to-end: this field ->
    # modal/entrypoint.py's preprocess dispatch -> fns.preprocess(overwrite=) -> BOTH the upstream
    # preprocess_dataset(..., overwrite=) and the signet-native encode_mask_dataset(..., overwrite=).
    # Both were previously pinned literal ``overwrite=False`` with no config knob and no CLI flag —
    # the repaint-and-retry r1 loop (repaint a mask, re-run --mode preprocess against the same
    # preprocessed_data_root) could never re-encode. Default False keeps every existing config's
    # encode byte-identical; an operator flips this to force a full re-encode of an unchanged
    # manifest (e.g. after a mask repaint or a corrected reference clip).
    preprocess_overwrite: bool = Field(
        default=False,
        description="Force the gated `--mode preprocess` encode to OVERWRITE already-encoded "
        "outputs (latents/conditions/reference_latents/masks) instead of skipping them. Default "
        "False (today's behavior — skip existing outputs, unchanged). Set True for a deliberate "
        "full re-encode against an unchanged preprocessed_data_root (e.g. after a mask repaint).",
    )

    @field_validator("batch_size")
    @classmethod
    def _check_batch_size(cls, v: int) -> int:
        return validate_batch_size(v)

    @field_validator("caption_extension")
    @classmethod
    def _check_caption_extension(cls, v: str) -> str:
        # Same rule ``SourceSpec.caption_extension`` enforces on the per-source override, held here
        # for the run-level default: musubi appends it to the media stem VERBATIM, so a missing dot
        # silently looks for ``clip0001txt`` and every caption goes missing at once — which reads as
        # an empty-caption run, not as a config error.
        if not v.startswith("."):
            raise ValueError(
                f"data.caption_extension {v!r} must start with '.' — musubi appends it to the "
                f"media stem verbatim."
            )
        return v

    @field_validator("resolution_buckets")
    @classmethod
    def _check_resolution_buckets(cls, v: list[str]) -> list[str]:
        # WR-04: fail-fast at config load (step 1, pre-approval) — parse each WxHxF and enforce the
        # W%32 / H%32 / frame-law rules, so a burned-approval or garbage-bucket metered dispatch can
        # never happen. The entrypoint's _parse_resolution_buckets then operates on known-good strings.
        #
        # Phase 10: this is now a PRE-SCREEN that accepts a bucket valid under EITHER family's frame
        # law, because ``DataConfig`` is a sub-model and cannot see ``model.family``. The
        # FAMILY-EXACT law is re-asserted in ``SignetConfig._cross_field_checks``, which does know the
        # family — so nothing is weakened at the SignetConfig level (an LTX config with H3 buckets
        # still dies at load, with the LTX message). A bucket invalid under BOTH laws still dies
        # right here, unchanged, and the LTX message is what an operator sees.
        try:
            validate_resolution_buckets(v)
        except ValueError as ltx_error:
            try:
                validate_h3_resolution_buckets(v)
            except ValueError:
                raise ltx_error from None
        return v

    @model_validator(mode="after")
    def _check_sources(self) -> "DataConfig":
        """Cross-SOURCE checks. Fail-fast at config load, CPU, before any dispatch.

        What is NOT here, because it already fires: every PER-SOURCE rule lives on ``SourceSpec``
        and runs as part of this model's own nested validation — ``num_repeats``/``batch_size``/
        ``frame_sample``/``frame_stride``/``max_frames`` positivity (pydantic ``ge=1``), the
        kind<->extraction coherence, and the ``N*4+1`` ``target_frames`` refusal that names the
        value musubi would have silently floored to. Re-asserting them here would be a second
        implementation of one law, which is the failure this schema keeps naming. What is left is
        exactly the part one source cannot see: the other sources.

        ``check_cache_collisions`` is DELEGATED, not reimplemented — it is the same function
        ``render_musubi_toml`` raises on, so the config-load refusal and the render-time refusal
        cannot disagree, and it lands here at $0 instead of as a traceback out of a renderer the
        operator did not know was running.
        """
        if self.sources is None:
            return self
        if not self.sources:
            raise ValueError(
                "data.sources is present but EMPTY. musubi needs at least one [[datasets]] block; "
                "a run with none would cache nothing and train on nothing. Remove the key to take "
                "the single-root behaviour, or declare at least one source."
            )
        problems = [
            *check_duplicate_ids(self.sources),
            *check_cache_collisions(self.sources, data_root=self.preprocessed_data_root),
        ]
        if problems:
            raise ValueError(
                "; ".join(problems)
                + ". Two views of one corpus are two blocks PRECISELY because they are two caches "
                "(the cache filename carries the SOURCE video's size, never the training "
                "resolution). Sharing one cache directory makes musubi write two extractions' "
                "latents into it with no warning, and musubi's default cache pruning then makes "
                "the two datasets delete each other's files."
            )
        return self


class LoraConfig(_Base):
    """Mirrors native ``LoraConfig`` defaults (rank/alpha/target_modules)."""

    # rank == alpha -> PEFT scale 1.0 -> clean PEFT->LTX key conversion (HANDOFF.md). 64 is the operator's
    # choice for more identity capacity; the prior project's validated likeness value was 42 (03-CONTEXT D-OFF).
    rank: int = Field(default=64, ge=2)
    alpha: int = Field(default=64, ge=1)
    dropout: float = Field(default=0.0, ge=0.0, le=1.0)
    # Phase 10 (H3-02): an OPTIONAL OVERRIDE, no longer a hard LTX default. ``None`` means "use the
    # family default", which ``SignetConfig`` resolves (it is the only object that knows the family)
    # and writes back in place, so every downstream consumer of ``cfg.lora.target_modules`` stays
    # family-correct without having to learn a new accessor.
    #
    # ⚠ Why this is a CORRECTNESS change, not an ergonomic one: the LTX-shaped list does NOT fail
    # loud on H3. H3's ``ff.net.0.proj`` / ``ff.net.2`` leaf names are byte-identical to LTX's, so
    # the LTX default still matches 104 H3 modules (100 main + 4 token_refiner). ``train/loop.py``'s
    # "No trainable parameters found. Is LoRA applied?" guard only fires on an EMPTY trainable set,
    # so it never fires — and a metered A100 run proceeds on an attn-blind, refiner-polluted,
    # ~1/3-capacity adapter that produces plausible-but-wrong output. There is no runtime backstop
    # behind this default; family selection is what moves that failure to config load.
    # Pinned by ``tests/test_h3_lora_targets.py::test_ltx_default_on_h3_fails_silently_not_loud``.
    #
    # A bare ``str`` is a PEFT target REGEX (H3's form, matched with ``re.fullmatch``); a list is the
    # LTX suffix form. Both are legal operator overrides.
    target_modules: list[str] | str | None = Field(
        default=None,
        description="LoRA target override. None (the default) selects the FAMILY default: the H3 "
        "path regex when model.family == 'h3', else the ten LTX suffixes "
        "(LTX_DEFAULT_LORA_TARGETS). A list is the LTX suffix form; a bare string is a PEFT target "
        "regex. Resolved and written back by SignetConfig at config load.",
    )


class ModelConfig(_Base):
    """Mirrors native ``ModelConfig`` — model IDs carried as DATA (native object hydrated Modal-side).

    The IDs are string filenames/dir-names under the Modal ``WEIGHTS_DIR``; they are NOT
    FS-validated locally (Pitfall 1 — existence is checked Modal-side where the Volume mounts).
    """

    model_id: str = Field(
        default="ltx-2.3-22b-dev.safetensors",
        description="Checkpoint filename under WEIGHTS_DIR — read Modal-side, never FS-checked here.",
    )
    text_encoder_id: str = Field(
        # [A1] Pin the full `-it` variant to match enochiatron's validated loader and keep the
        # D-02 oracle a true numerical diff. CLAUDE.md lists the `-qat-q4_0-unquantized` variant;
        # A1 deliberately diverges from it — flag the discrepancy to the operator before any infer phase.
        default="gemma-3-12b-it",
        description="[A1] Gemma dir under WEIGHTS_DIR; CLAUDE.md lists the -qat-q4_0 variant.",
    )
    # Phase 10 (H3-02): the MODEL-FAMILY discriminator. An EXPLICIT field, deliberately NOT a
    # filename sniff — ``models/loader.py::base_variant_of()`` classifies the LTX dev/distilled
    # variants by inspecting the ``.safetensors`` FILENAME, and that technique does not transfer:
    # H3's model IDs are DIRECTORIES under WEIGHTS_DIR (``minimax-h3/transformer_ref``,
    # ``minimax-h3/text_encoder``, ``minimax-h3/vae``, ``minimax-h3/audio_vae``), so there is no
    # suffix to sniff and any heuristic would be a guess. Defaults to ``ltx`` so every pre-Phase-10
    # config loads byte-identically.
    # Family #4 ``wan`` (slice A) is a RUNNER family, not a fourth native backend: musubi-tuner owns
    # its caching, encoding and training loop, and signet owns the manifest that produced its
    # dataset TOML plus the gate and the ledger. It is a family rather than a seventh ``--mode`` for
    # the same reason h3 and qwen_edit were — six dispatches, one gate, one ledger.
    family: Literal["ltx", "h3", "qwen_edit", "qwen_image", "wan"] = Field(
        default="ltx",
        description="Model FAMILY discriminator ('ltx' | 'h3' | 'qwen_edit' | 'wan'). Selects the "
        "LoRA target form (LTX suffix list vs the H3 path regex vs the Qwen 14-leaf path regex) "
        "and which frame law / budget checks run at config load. Explicit by design: H3 model IDs "
        "are directories and Qwen-Image-Edit's is a bare .safetensors filename indistinguishable "
        "in SHAPE from LTX's, so there is nothing to sniff in either case. 'wan' is the "
        "musubi-tuner RUNNER family (consumes data.sources as rendered TOML; native families "
        "consume it as a train-stage mixture).",
    )
    # LTX-2.5 Stage 1 (issue #53 / LTX25_UPSTREAM_DIFF.md) — the checkpoint GENERATION
    # discriminator, meaningful only under model.family == "ltx". Deliberately a SEPARATE field
    # from `family`, not a fifth family value (see LTX25_STAGE1_DESIGN.md §0): 2.5 is still the
    # LTX transformer/VAE/Gemma backend, still trained through train/loop.py's LTX default step —
    # making it a family would force every LTX-only field (frame law, resolution buckets,
    # ic_lora/inpaint/a2v knobs) to be duplicated or bypass the lean field-split guard. Explicit by
    # design for the SAME reason `family` is explicit: the Modal image graph is built at
    # module-import time (modal/app.py), before any GPU container or checkpoint byte exists, so
    # nothing can be auto-detected from the weights before the image is already chosen. Default
    # "2.3" keeps every existing config byte-identical.
    ltx_generation: Literal["2.3", "2.5"] = Field(
        default="2.3",
        description="LTX checkpoint GENERATION discriminator, meaningful only when "
        "model.family == 'ltx'. Explicit by design — NOT sniffed from model_id or the "
        "checkpoint's embedded metadata (mirrors the family field's own reasoning). Default "
        "'2.3' keeps every existing config byte-identical. Set '2.5' to route through "
        "ltx25_preprocess/ltx25_train (ltx25_gpu_image, LTX25_COMMIT_SHA) instead of "
        "preprocess/train. A non-default value under model.family != 'ltx' is refused by "
        "SignetConfig._cross_field_checks (lean field-split).",
    )
    wan_engine: Literal["musubi", "native"] = Field(
        default="musubi",
        description="Wan TRAINING-ENGINE discriminator, meaningful only when model.family == "
        "'wan' (the ltx_generation shape, same reasoning). 'musubi' (default — every existing "
        "config byte-identical) runs kohya-ss/musubi-tuner via the LOCKED transcription recipe: "
        "lora.*/training.* are REFUSED there because the recipe overrides them. 'native' runs "
        "signet's own loop (train/wan_step.py, sigma-uniform shift-free per the oracle's own "
        "metadata) and READS lora.rank/alpha/dropout and the training block — the full knob "
        "surface, which is the engine's reason to exist. A non-default value under "
        "model.family != 'wan' is refused by _cross_field_checks (lean field-split).",
    )
    wan_generation: Literal["2.1", "2.2"] = Field(
        default="2.1",
        description="Wan checkpoint GENERATION discriminator, meaningful only when model.family "
        "== 'wan' (the ltx_generation shape). '2.1' (default — every existing config "
        "byte-identical) is the single-DiT t2v-14B recipe. '2.2' is the A14B mixture of two "
        "experts trained ONE LoRA PER EXPERT (runners/wan_musubi.WAN22_MUSUBI_RECIPE, "
        "transcribed from lora-gym): model_id names ONE expert's DiT, wan_expert says which, "
        "wan_task picks t2v-A14B / i2v-A14B, and clip_id must be UNSET (no open-CLIP branch). "
        "musubi engine only for now — wan_engine 'native' + '2.2' is refused (Step 2 of the "
        "Lane 2 design). A non-default value under model.family != 'wan' is refused.",
    )
    wan_task: Literal["t2v", "i2v"] = Field(
        default="t2v",
        description="Wan training task. Under generation 2.1 only 't2v' is legal (the locked "
        "recipe is t2v-14B). Under 2.2 it selects --task t2v-A14B / i2v-A14B AND the expert "
        "boundary (875 / 900) AND whether the latent cache is written with --i2v. A "
        "non-default value under model.family != 'wan' is refused.",
    )
    wan_expert: Literal["high", "low"] | None = Field(
        default=None,
        description="Wan 2.2 ONLY: which expert this run trains — 'high' (timesteps "
        "[boundary, 1000], dim 8, lr 1e-4) or 'low' ([0, boundary], dim 42, lr 8e-5). REQUIRED "
        "under generation 2.2, refused under 2.1 and under every other family. The entrypoint "
        "gap check additionally requires model.model_id's filename to name the same expert, "
        "so a 'high' run cannot be handed the low-noise DiT.",
    )
    vae_id: str | None = Field(
        default=None,
        description="H3 / qwen_edit: VAE dir or file under WEIGHTS_DIR (e.g. 'minimax-h3/vae', "
        "'qwen_image_vae.safetensors'). None for LTX, whose VAE ships inside the single checkpoint. "
        "Legal families are declared in _FAMILY_ONLY_MODEL_IDS. DATA only — never FS-checked here "
        "(Pitfall 1).",
    )
    audio_vae_id: str | None = Field(
        default=None,
        description="H3-only: audio VAE dir under WEIGHTS_DIR (e.g. 'minimax-h3/audio_vae'). None "
        "for LTX. DATA only — never FS-checked here (Pitfall 1).",
    )
    # Wan 2.1 is the first signet family with TWO text-side encoders. musubi loads an open-CLIP
    # XLM-RoBERTa-Large ViT-H/14 ALONGSIDE the umT5 text encoder (``train_kohya.py:78-82,139``), so
    # there is no existing slot to reuse and none to derive from.
    #
    # ⛔ Composing this from ``text_encoder_id`` is the one tempting shortcut and it is wrong in the
    # way that costs money: musubi would be handed a umT5 checkpoint where it expects open-CLIP,
    # inside a metered container, AFTER the latent cache pass has already run — and the failure
    # reads as a musubi bug rather than as a config that never named a CLIP encoder.
    clip_id: str | None = Field(
        default=None,
        description="wan-only: the open-CLIP XLM-RoBERTa-Large ViT-H/14 encoder under WEIGHTS_DIR "
        "(musubi's --clip). Wan 2.1 needs it ALONGSIDE the umT5 text encoder named by "
        "text_encoder_id — it is a second encoder, never a substitute and never derivable from the "
        "first. None for every other family. Legal families are declared in _FAMILY_ONLY_MODEL_IDS. "
        "DATA only — never FS-checked here (Pitfall 1).",
    )
    # D-10-DEF-14. A DISTINCT field, deliberately NOT a second meaning for ``model_id`` and
    # deliberately NOT derived from it. ``model_id`` names the transformer PARTITION
    # (``minimax-h3/transformer_ref``) — the meaning ``h3_train`` and ``h3_loader`` depend on, proven
    # across five dispatches — and a pipeline needs the ROOT that holds every partition plus the
    # index. Deriving the root as ``Path(model_id).parent`` would work today and would be a
    # convention no config states and nothing checks; naming it is one line and cannot drift.
    pipeline_root_id: str | None = Field(
        default=None,
        description="h3 / qwen_edit: the diffusers pipeline ROOT dir under WEIGHTS_DIR (e.g. "
        "'minimax-h3', 'qwen-image-edit-2511') — the directory holding model_index.json and every "
        "component partition. NOT the same as model_id, which names the transformer partition "
        "INSIDE this root. On h3: required by `--mode sample`, unused by train/preprocess. On "
        "qwen_edit: required by preprocess and train, for TWO distinct reasons — (1) the "
        "Qwen2.5-VL PROCESSOR lives in the root's `processor/` subfolder, not beside the text "
        "encoder, and (2) it is the `config_source` a single-file transformer load needs, because "
        "diffusers' infer_diffusers_model_type has no Qwen branch on the pinned version. DATA "
        "only — never FS-checked here (Pitfall 1).",
    )


class Ltx25Config(_Base):
    """LTX-2.5 split-checkpoint tunables (issue #53 Stage 1 / LTX25_STAGE1_DESIGN.md §1).

    Every field defaulted, so every ``ltx_generation == '2.3'`` config (i.e. every config that
    exists today) loads byte-identically. Only meaningful when ``model.ltx_generation == '2.5'`` —
    NOT keyed off ``model.family`` (family stays ``'ltx'`` for both generations; see the design's
    §0). ``SignetConfig._cross_field_checks`` carries the REVERSE guard: a non-default value here
    while ``ltx_generation != '2.5'`` is refused at config load, the same lean-field-split
    discipline as the h3/qwen_edit blocks, but keyed off a GENERATION field instead of family —
    recorded here so a future reader does not assume every reverse-guard checks ``model.family``.
    """

    checkpoint_layout: Literal["monolith", "split"] = Field(
        default="monolith",
        description="Whether model.model_id names one monolithic .safetensors (transformer + "
        "VAE + audio VAE packed together, the LTX-2.3 shape) or a split pack (transformer-only "
        "file; VAE/audio-VAE/duration-head live in separate files named below). "
        "[v1.2.0 verified] ltx_trainer.model_loader.load_model() gained optional "
        "video_vae_path=/audio_vae_path= kwargs precisely for this split case; omitting them "
        "on a split transformer-only checkpoint raises inside resolve_video_vae_path/"
        "resolve_audio_vae_path (is_split_transformer() reads the checkpoint's own embedded "
        "metadata to detect this — see LTX25_UPSTREAM_DIFF.md §C).",
    )
    video_vae_path: str | None = Field(
        default=None,
        description="Split layout ONLY: video-VAE .safetensors filename under WEIGHTS_DIR. "
        "REQUIRED (fail-fast at config load, not at GPU runtime) when checkpoint_layout == "
        "'split' — the upstream resolver raises ValueError on a split transformer-only "
        "model_id with no override, and this design moves that failure off a metered "
        "container. Refused (must stay None) when checkpoint_layout == 'monolith'.",
    )
    audio_vae_path: str | None = Field(
        default=None,
        description="Split layout ONLY, and a2v-on-2.5 is OUT OF SCOPE for Stage 1 — this field "
        "exists so the config surface is forward-declared for Stage 2/3, not because Stage 1 "
        "reads it. models.ltx25_loader.load_ltx25_components refuses with_audio_vae_encoder=True "
        "outright (raises NotImplementedError) rather than silently omitting the split-path "
        "resolution guard the standalone load_audio_vae_encoder was never extended with upstream "
        "(LTX25_UPSTREAM_DIFF.md §A row 2 — a silent meta-device encoder otherwise).",
    )


class H3Config(_Base):
    """MiniMax-H3 (Hailuo 3.0) tunables — Phase 10, every locked D-10-* decision as a FIELD.

    D-NOHARDCODE: none of these may ever be a literal in code. Each one is documented, defaulted to
    the decided value, and fail-fast validated BEFORE any GPU is touched. The measured budget triple
    (``gpu_usable_gib`` / ``resident_gib`` / ``mib_per_packed_row``) is config-first, and TOGETHER
    with ``modal_gpu`` — the TRAIN-tier booking the entrypoint threads to ``h3_preprocess`` /
    ``h3_train`` — an H200 escalation is a YAML edit rather than a code change. Editing the triple
    ALONE is refused at config load (``validate_h3_gpu_budget_coherence``): it would only disarm
    the local OOM refusal while the stages still boot the default A100-80GB. Escalating the
    booking ALONE, with ``modal.hourly_rate_usd`` left at its A100 default, is also refused
    (``validate_h3_gpu_rate_coherence``): the pre-approval cost print would price the escalated
    card at A100 money.

    Only meaningful when ``model.family == 'h3'``; ``SignetConfig`` carries the bidirectional lean
    field-split REVERSE guard that rejects a non-default value under any other family, so this block
    can never be silently ignored.

    Deliberately NOT a field here: any ``arch_smoke_only``-style mode switch. ``run_h3_arch_gate``
    fires unconditionally at the front of BOTH the H3 preprocess and train dispatches, so
    abort-before-spend is already guaranteed by every real dispatch — and P10-1 proved the
    architecture on live weights (10/10 constants, 300/300 targets against real ``named_modules``).
    A knob here would let a domain/recipe config block change a Modal function's OPERATIONAL mode.
    """

    reference_image_short_edge: int = Field(
        default=H3_PHASE10_REFERENCE_SHORT_EDGE,
        ge=256,
        description="Short edge each reference IMAGE is re-encoded at. The true H3 spec is 2048; "
        "Phase 10 runs 896 because the WORST reference pair (C+008) is 12,394 packed rows there — "
        "within 0.3% of the 12,362-row configuration measured PASSING on a real A100 at 76.36 GiB — "
        "while at 1024 it is 14,026 and six of the twelve character-by-environment pairs exceed the "
        "ceiling. VAE latents cannot be spatially downscaled after the fact, so a higher-fidelity "
        "campaign needs a full re-encode; budget for it. Must be a multiple of 32.",
    )
    reference_dropout: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="D-10-REFDROP: P(drop the reference conditioning for a training sample). Field "
        "precedent is ~10%; ours is deliberately more aggressive on a small corpus. If the reference "
        "pathway UNDERFITS, this is the first suspect.",
    )
    reference_pair_seed: int = Field(
        default=42,
        description="D-10-PAIRSEED: seed for the fixed round-robin reference-pair assignment, so "
        "which refs a sample gets is reproducible and debuggable across runs. Revisitable.",
    )
    references_per_sample: int = Field(
        default=H3_PHASE10_REFERENCES_PER_SAMPLE,
        description="The reference SLOT COUNT. 2 (the default) is the Ref2VA operator ruling: a "
        "non-environment segment gets two rotating character refs; an environment segment gets one "
        "rotating character ref plus the environment ref, which SUBSTITUTES for the second character "
        "slot rather than being appended. Feeding all three character refs every time would make "
        "conditioning CONSTANT across the corpus, so the model could not learn what varies and would "
        "be free to copy the reference wholesale (the [precedent] copy-collapse failure) — rotating "
        "pairs make identity the INVARIANT. D-10-ASYM is still honored: the reference REGIME "
        "(character+character vs character+environment) still varies; only the COUNT is fixed. "
        "0 = NO-REFERENCE training (ALPHA — smoke-tested only, no end-to-end run exists): no slot "
        "resolution, no ref latent rows, no Qwen vision blocks, loss over every target row; the "
        "ref-only knobs (reference_dropout etc.) must stay at their defaults (reverse guard below). "
        "PR #6 (single-control) adds 1; PR #51 (explicit-manifest sequence tasks) adds 3 — the "
        "allowlist unions to {0, 1, 2, 3} on merge. 3 is EXPLICIT-MANIFEST ONLY: every row must "
        "supply its own 'reference_paths', never a 'character_references' pool — see "
        "_check_references_per_sample for why the pool branch stays capped at 2.",
    )
    environment_ref_last: bool = Field(
        default=True,
        description="D-10-REFORDER: the environment reference always occupies the LAST slot. H3 "
        "imposes no slot semantics, but order IS load-bearing twice over — it fixes the <Picture i> "
        "labels and advances the shared rotary clock — so a different order is a different request. "
        "The house order must be applied CONSISTENTLY between training and inference.",
    )
    prompt_tokens_estimate: int = Field(
        default=H3_NOMINAL_PROMPT_TOKENS,
        ge=1,
        description="Token budget the packed-seq_len preflight assumes for the caption. An ESTIMATE "
        "used ONLY for the budget check — it is never the real tokenization, which happens Modal-side "
        "against the actual text encoder.",
    )
    text_encoder_layer: int = Field(
        default=50,
        ge=0,
        description="Qwen3-VL hidden_states[50] of its 64 layers is the text-conditioning source. "
        "The FINAL layer is post-norm and off-distribution — a final-layer pre-encode is silently "
        "wrong at the correct shape. NOTE: the 50 here is a numerical COINCIDENCE with the DiT's "
        "num_layers = 50; the two must never be conflated.",
    )
    t_visual_cond: float = Field(
        default=H3_VISUAL_CONDITION_PIN,
        ge=0.0,
        le=1.0,
        description="D-10-REFPIN: the TRAINING-time noise level the visual reference rows are "
        "pinned at, applied as max(t_video, t_visual_cond). NOTE H3's INVERTED time convention "
        "(t = 1 - sigma, so t = 1 is CLEAN and x_t = t*x0 + (1-t)*eps): 0.999 means 'almost clean', "
        "not 'almost pure noise'. The default is the imported inference constant "
        "(train/h3_step.H3_VISUAL_CONDITION_PIN, itself modular_pipeline.py::keyframe_noise_aug) so "
        "the harvest is faithful out of the box — but D-10-REFPIN is explicit that the SAMPLER's "
        "anchor level and the TRAINING augmentation are separate decisions, so this is a field "
        "rather than a constant. Lowering it augments the references more aggressively, which is a "
        "copy-collapse lever alongside reference_dropout; latent-noise 'poisoning' beyond this pin "
        "is deliberately NOT how this codebase regularizes references (P10-0c: the field "
        "regularizes in IMAGE space — jitter, dropout, cross-pair construction).",
    )
    audio_in_loss: bool = Field(
        default=False,
        description="D-10-AUDIO: whether target audio rows participate in the loss. Video-only means "
        "loss-MASKING, never architecture-skipping — H3 has no separate audio branch (audio is "
        "entangled through all 50 blocks). Target audio rows stay PRESENT and NOISED, matching the "
        "inference regime, and merely stay OUT of the loss. Do not teach the model to be silent.",
    )
    # The BOOKING half of the escalation lever, TRAIN-tier only. The budget triple below prices the
    # run; THIS is the card h3_preprocess / h3_train actually boot on — the entrypoint threads it
    # via .with_options(gpu=...) at dispatch, overriding the fns.py decorator default. RULING
    # (bundle PR-5 rework): h3_sample is deliberately NOT threaded from this field — it keeps its
    # own pre-existing SIGNET_H3_SAMPLE_GPU env override (#55), an orthogonal fix for a Qwen3-VL
    # text-encode OOM on a 3-reference render leg. Threading this field's default into h3_sample's
    # dispatch too would let .with_options(gpu=...) silently override an operator's exported env
    # var on every run that has not also escalated modal_gpu — regressing #55 by composition. The
    # two halves (this field + the budget triple) are coupled by validate_h3_gpu_budget_coherence
    # in _cross_field_checks; the booking + modal.hourly_rate_usd are coupled by
    # validate_h3_gpu_rate_coherence. normalize_h3_modal_gpu (field_validator below) canonicalizes
    # the stored value (Modal uppercases the string itself before booking), enforces the
    # single-GPU house rule (no ':<count>' / ',' fallback list), and shape-checks it against a
    # known-GPU allowlist — all BEFORE the cost print and the operator's approval.
    modal_gpu: str = Field(
        default=H3_DEFAULT_MODAL_GPU,
        min_length=1,
        description="The Modal GPU h3_preprocess and h3_train are dispatched onto (threaded via "
        ".with_options(gpu=...) at each gated dispatch, strictly after approval). ONE GPU string, "
        "never a fallback list or ':<count>' suffix (single-GPU house rule — enforced at load, "
        "not just documented here). h3_sample is NOT governed by this field; it keeps its own "
        "SIGNET_H3_SAMPLE_GPU env override (#55). An H200 escalation sets this AND the "
        "re-measured budget triple together — and modal.hourly_rate_usd must follow too, so the "
        "cost print stays honest (both couplings are enforced at config load, not merely advised "
        "here).",
    )

    @field_validator("modal_gpu")
    @classmethod
    def _normalize_modal_gpu(cls, v: str) -> str:
        return normalize_h3_modal_gpu(v)

    gpu_usable_gib: float = Field(
        default=H3_A100_80GB_USABLE_GIB,
        gt=0.0,
        description="MEASURED (P10-1b) usable VRAM on the booked GPU (modal_gpu). Config-first so "
        "an H200 escalation is a YAML edit, not a code change — but ONLY together with modal_gpu "
        "(and modal.hourly_rate_usd): raising this alone on the default A100-80GB booking is "
        "refused at config load (it would merely disarm the packed-seq_len OOM refusal, not move "
        "the hardware).",
    )
    resident_gib: float = Field(
        default=H3_RESIDENT_GIB_RANK64,
        gt=0.0,
        description="MEASURED (P10-1b) resident footprint: 61.73 GiB weights + the rank-64 LoRA "
        "inject. A different LoRA rank simply declares a different number.",
    )
    mib_per_packed_row: float = Field(
        default=H3_MIB_PER_PACKED_ROW,
        gt=0.0,
        description="MEASURED (P10-1b) marginal activation cost per packed row, gradient "
        "checkpointing ON. With the two fields above this yields the packed-row ceiling.",
    )
    target_aspect: tuple[int, int] = Field(
        default=H3_CAMPAIGN_ASPECT,
        description="Canvas aspect the packed-seq_len preflight resolves (short edge 768, area cap "
        "768*1344, each axis snapped to 32). 16:9 -> 1344x768 = 1008 rows per latent frame.",
    )
    character_reference_sizes: list[tuple[int, int] | tuple[int, int, str]] = Field(
        default_factory=list,
        description="(width, height[, label]) of each CHARACTER reference AFTER D-10-CROP. The "
        "operator's picks: IMG_3659 832x1248 (A), IMG_3725 2048x2048 (B), tmppvclbw6u 1037x1536 "
        "cropped to 1024 wide (C). Crop NEVER pad — padding injects a synthetic border the adapter "
        "would learn — and the crop must save the face. Labels flow into budget-refusal messages.",
    )
    environment_reference_sizes: list[tuple[int, int] | tuple[int, int, str]] = Field(
        default_factory=list,
        description="(width, height[, label]) of each ENVIRONMENT reference AFTER D-10-CROP: 029 "
        "1344x768, 000 1024x1024, 008 1456x816 cropped to 1440x800, 023 1344x768. SPLIT from the "
        "character list rather than one flat list because the budget validator must enumerate the "
        "REAL pairing domain (3 character pairs + 12 character-by-environment pairs = 15); a single "
        "flat list cannot express which images can pair with which, and pricing one nominal pair is "
        "exactly the failure H3-04 exists to prevent.",
    )

    # ── PREPROCESS-side durability knobs (h3_preprocess only) ─────────────────────────────────────
    # The pre-encode pushes the whole corpus through Qwen3-VL-32B (PHASE A) before the VAEs run
    # (PHASE B), so a raise or a preemption late in PHASE B used to discard hours of paid encoder
    # work: the only commit sat at the very end, and a re-dispatch started at row 0. These two knobs
    # are the resume contract — periodic commits bound the loss window, skip-if-present makes a
    # re-dispatch continue instead of re-pay.
    preprocess_commit_every: int = Field(
        default=8,
        ge=1,
        description="Commit the dataset Volume after every N samples PHASE B completes, so a "
        "container death mid-corpus loses at most N samples' work instead of the entire "
        "Qwen3-VL-32B pass (the documented five-containers-died-at-the-top loss, fns.py). Default 8 "
        "bounds the re-pay window to minutes; 1 is maximally durable but pays a Volume commit per "
        "sample, larger values amortize the commit latency across more samples at risk.",
    )
    preprocess_overwrite: bool = Field(
        default=False,
        description="Re-encode samples whose FOUR source files (h3_latents / h3_conditions / "
        "h3_reference_latents / h3_audio_latents) already exist under the output root. Default "
        "False = resume: a re-dispatch skips quartet-complete samples and only pays for what the "
        "previous container never finished (mirroring encode_mask_dataset's overwrite=False). "
        "WARNING: resume assumes the SAME recipe wrote the cache -- after changing anything that "
        "alters the "
        "encode (reference_image_short_edge, target frames/aspect, the reference set), set this "
        "True or point data.preprocessed_data_root at a fresh directory, because a skipped sample "
        "is trusted as-is.",
    )

    # ── RENDER-side knobs (h3_sample only) ────────────────────────────────────────────────────────
    # These live on the h3 block rather than on `validation` on purpose. `validation` is shared with
    # the LTX family, and the LTX `sample` path consumes none of them — a field there would be
    # SILENTLY IGNORED under LTX, which is the exact anti-pattern the lean field-split exists to
    # prevent. Here the REVERSE guard on SignetConfig refuses a non-default value under any non-h3
    # family, so setting one on an LTX config is a config-load error rather than a no-op.
    render_merge_adapter: bool = Field(
        default=True,
        description="D-10-DEF-19: MERGE the LoRA delta into the base weights before the ADAPTER "
        "render column, so the adapted forward costs exactly what the base forward costs. MEASURED "
        "(render app ap-ENw0kWTvmlfm4WhoYtc7KT, 6/6 base clips written then 0/6 adapter clips): the "
        "adapter column died in transformer block 0 of denoise step 0 trying to allocate 6.88 GiB "
        "with 6.70 GiB free / 72.54 GiB in use and only 103 MiB reserved-but-unallocated (so not "
        "fragmentation), and the failing frame was `lora_B`'s own F.linear inside "
        "`result + lora_B(lora_A(dropout(x))) * scaling` (peft 0.20.0 lora/layer.py:1058) beneath "
        "the SwiGLU up-projection `ff.net.0.proj` (diffusers activations.py:144). INFERRED from that "
        "expression, not measured: the unmerged path needs roughly TWICE the failing allocation in "
        "extra headroom, since `lora_B`'s output, the `* scaling` temporary and the `+` result are "
        "all the shape of the base output — none of which the base path allocates at all. Merged, "
        "PEFT takes its `elif self.merged: result = self.base_layer(x)` branch, which is byte-for-"
        "byte the base column's allocation profile. Set False only on a card with well over ~14 GiB "
        "of spare headroom beyond the base column's measured peak, where the unmerged path's "
        "slightly higher arithmetic precision (the delta accumulates in activation space rather "
        "than through one bf16 weight-space add) is worth the VRAM.",
    )
    render_offload_reserve: str = Field(
        default="12GB",
        description="`memory_reserve_margin` handed to diffusers' "
        "`ComponentsManager.enable_auto_cpu_offload`. ⚠ VERIFIED SEMANTICS, because the obvious "
        "reading is wrong and cost a render: this is NOT a standing VRAM reservation. It is a "
        "one-shot EVICTION THRESHOLD consulted only inside `CustomOffloadHook.pre_forward`, and only "
        "when the component being called is not already on the execution device "
        "(components_manager.py:86-119). `AutoOffloadStrategy` subtracts it from `mem_get_info()[0]` "
        "to decide WHICH OTHER components to push to CPU (:189); once the component is resident, "
        "activations are free to consume every remaining byte. Raising it cannot rescue an "
        "activation-peak OOM — when the strategy already logs `no combination of models to offload "
        "to cpu is found, offloading all models` (:233) it has evicted everything there is to evict "
        "and its effect is maximal. Units follow huggingface `convert_file_size_to_int`: a `GB` "
        "suffix is 10^9 bytes, `GIB` is 2^30 — they are NOT the same number.",
    )
    render_checkpoint_name: str = Field(
        default="",
        description="PIN the checkpoint DIRECTORY NAME the render probes (e.g. "
        "'checkpoint-step-00300-loss-0.0890'), relative to CHECKPOINTS_DIR/<output_dir>. Empty "
        "(default) = `CheckpointManager.find_latest()`, the historical behaviour, byte-identically. "
        "Why this exists: the render directory is keyed on the render's IDENTITY, and the checkpoint "
        "name is part of that key — so while a training run is LIVE, `find_latest()` resolves a new "
        "checkpoint every `checkpoint_every` steps and every re-dispatch lands in a FRESH directory "
        "with nothing to resume. The identity-keyed resume is correct; it just cannot survive a "
        "moving adapter. Pinning makes a re-dispatch continue the render it started. There is "
        "deliberately no LTX equivalent yet — the LTX `sample` path still resolves find_latest only.",
    )

    @field_validator("render_offload_reserve")
    @classmethod
    def _check_render_offload_reserve(cls, v: str) -> str:
        # Parsed Modal-side by `convert_file_size_to_int`, which raises a bare ValueError deep inside
        # enable_auto_cpu_offload — i.e. AFTER eight components (~134 GiB of reads) have loaded. A
        # typo is a config error; make it one, here, for free.
        if not re.fullmatch(r"\d+(\.\d+)?\s*(B|KB|MB|GB|TB|KIB|MIB|GIB|TIB)", v.strip().upper()):
            raise ValueError(
                f"h3.render_offload_reserve={v!r} is not a size huggingface's "
                "convert_file_size_to_int can parse. Expected a number plus one of "
                "B/KB/MB/GB/TB/KIB/MIB/GIB/TIB (e.g. '12GB', '11.2GiB'). Note GB is 10^9 and GIB is "
                "2^30 — they are different numbers."
            )
        return v

    @field_validator("render_checkpoint_name")
    @classmethod
    def _check_render_checkpoint_name(cls, v: str) -> str:
        # A NAME, never a path. `ckpt_root / <value>` with an absolute value REPLACES the prefix and
        # a '..' escapes the mount (the WR-09 pathlib-join contract every operator-authored path in
        # this schema obeys). Empty is the documented "use find_latest" sentinel.
        if not v:
            return v
        if v != Path(v).name or v in {".", ".."}:
            raise ValueError(
                f"h3.render_checkpoint_name={v!r} must be a bare directory NAME under "
                "CHECKPOINTS_DIR/<output_dir> (e.g. 'checkpoint-step-00300-loss-0.0890'), never a "
                "path. pathlib join semantics let an absolute value replace the Volume prefix and "
                "'..' escape it."
            )
        return v

    @field_validator("reference_image_short_edge")
    @classmethod
    def _check_reference_short_edge(cls, v: int) -> int:
        # Both sides of the H3 arch snap every axis to 32 (vae_spatial_compression 16 * patch 2), so
        # a non-multiple silently re-rounds and the config's declared fidelity is a lie.
        if v % H3_CANVAS_MULTIPLE != 0:
            raise ValueError(
                f"invalid reference_image_short_edge {v}: must be a multiple of "
                f"{H3_CANVAS_MULTIPLE} (vae_spatial_compression 16 * patch_size 2). H3 rounds every "
                f"axis to {H3_CANVAS_MULTIPLE} internally, so a non-multiple would silently encode "
                f"at a different size than the config declares. Nearest valid: "
                f"{max(H3_CANVAS_MULTIPLE, round(v / H3_CANVAS_MULTIPLE) * H3_CANVAS_MULTIPLE)}."
            )
        return v

    @field_validator("references_per_sample")
    @classmethod
    def _check_references_per_sample(cls, v: int) -> int:
        # THE UNION, LIVE (2026-08-16): #6 (single-control, adds 1) and the no-ref ALPHA (adds 0)
        # merged to main first; #51 (explicit-manifest sequence tasks, adds 3) widened it again --
        # the documented union is now {0, 1, 2, 3}.
        # 1 -- single-control tasks (operator ruling 2026-08-07: hero keyframe model, one start
        #      extreme in / one end extreme out); everything downstream already handled 1 and a
        #      single reference is strictly CHEAPER (5,040 vs 7,848 packed rows at 16:9).
        # 0 -- NO-REFERENCE training (ALPHA -- smoke-tested only: one 50-step metered smoke, no
        #      end-to-end run; --mode sample refused at 0 pending the t2va render leg).
        # 3 -- EXPLICIT-MANIFEST sequence tasks (operator ruling 2026-08-16: the keyframe
        #      sequence model, first / middle / last keyframe OF THE CLIP). Added here because
        #      BOTH of the original refusal's reasons were checked and neither survives for a
        #      corpus that names its references per sample:
        #        * "three slots were never priced" -- they are now. h3_packed_seq_len prices a
        #          22-frame 16:9 target with three 1344x768 references at short_edge 768, at
        #          PROMPT_TOKENS=200 (the caption-length estimate this pricing table used; the
        #          field's own nominal default of 96 prices the same shape at 13,298), at
        #          13,402 packed rows against a computed A100-80GB ceiling of 13,777. It only
        #          fits at 768; at 896 it is 15,586 and is correctly refused by the budget.
        #        * "rotating character refs would make conditioning CONSTANT and invite
        #          copy-collapse" -- that argument is about the POOL branch. A row carrying
        #          `reference_paths` never enters it: `_h3_resolve_references` takes the
        #          `if explicit:` branch and uses the manifest list verbatim, so the references
        #          vary per sample by construction and carry no fixed identity to copy.
        #      At train time the 3-of-3 selection arm enumerates exactly one combination, so it
        #      is the identity permutation -- there is no rotation to collapse toward.
        # >3 stays refused: 4 slots are unpriced and would exceed the ceiling at any usable
        # reference size.
        if v not in (0, 1, H3_PHASE10_REFERENCES_PER_SAMPLE, 3):
            raise ValueError(
                f"invalid references_per_sample {v}: the slot count is 0 (NO-REFERENCE training, "
                f"ALPHA), 1 (single-control), {H3_PHASE10_REFERENCES_PER_SAMPLE} (Ref2VA -- a "
                f"non-environment segment gets two rotating character refs; an environment segment "
                f"gets one rotating character ref plus the environment ref, which SUBSTITUTES for "
                f"the second character slot), or 3 (explicit-manifest sequence tasks, where every "
                f"row supplies its own `reference_paths` and the pool/rotation branch is never "
                f"taken). Counts above 3 were never priced by the packed-sequence budget and "
                f"would OOM a metered container."
            )
        return v

    @model_validator(mode="after")
    def _check_no_reference_fields(self) -> "H3Config":
        # NO-REFERENCE (ALPHA) reverse guard — the same bidirectional lean field-split shape as the
        # ic_lora / inpaint / a2v guards on their blocks: a ref-only knob set while the slot count
        # is 0 would be SILENTLY ignored (there are no slots for it to act on), so it dies at
        # config load naming the offending field(s). The budget triple / prompt estimate / aspect /
        # audio_in_loss / text_encoder_layer still act at 0 and stay free. The three render_* knobs
        # (render_checkpoint_name / render_merge_adapter / render_offload_reserve) are DELIBERATELY
        # left free even though --mode sample is REFUSED at 0 slots today: they are inert until the
        # t2va render leg lands (the tracked no-ref follow-up), and rejecting them would force a
        # config edit the moment it does. Inert-but-free is a documented choice here, not drift.
        if self.references_per_sample == 0:
            # Defaults are read off the FIELD DEFINITIONS (not a pristine instance — instantiating
            # one inside its own model_validator would recurse), so a default change is covered
            # automatically and the guard cannot drift out of sync (T-10-05-T, same as the family
            # guard).
            ref_only = (
                "reference_image_short_edge",
                "reference_dropout",
                "reference_pair_seed",
                "environment_ref_last",
                "t_visual_cond",
                "character_reference_sizes",
                "environment_reference_sizes",
            )
            nondefault = [
                name
                for name in ref_only
                if getattr(self, name)
                != H3Config.model_fields[name].get_default(call_default_factory=True)
            ]
            if nondefault:
                raise ValueError(
                    f"H3 reference field(s) {nondefault} set while references_per_sample is 0 "
                    f"(NO-REFERENCE, ALPHA): with zero reference slots these knobs act on nothing "
                    f"and would be silently ignored (lean field-split — no silently-ignored config "
                    f"block). Remove them, or set references_per_sample: 2 for Ref2VA."
                )
            return self
        # NOTE: the MIRROR direction of the guard above (#31 finding 1 — a 1- or 2-slot config
        # with BOTH size lists left empty) is deliberately NOT here. This validator runs on every
        # ``H3Config`` instance, including the all-default nested block an LTX/qwen_edit config
        # carries for free (``references_per_sample`` defaults to
        # ``H3_PHASE10_REFERENCES_PER_SAMPLE`` while the size lists default to empty, so the
        # all-default combination is exactly the shape the mirror guard would refuse) — a
        # sub-model cannot see ``model.family`` (same reason the frame-law / resolution-bucket
        # checks live on ``SignetConfig`` instead of here, per the comment at H3Config's `family`
        # field). The mirror guard is asserted in ``SignetConfig._cross_field_checks``'s h3 branch,
        # where the family is known to actually BE h3.
        #
        # ENVIRONMENT-REFS-NEED-2-SLOTS (#39 finding 1) — an environment reference SUBSTITUTES for
        # the LAST character slot (never appended), so it needs >= 2 total slots to have a
        # character slot to substitute for. `resolve_reference_slots` (conditioning/h3_ref.py) and
        # `H3RefStrategy._resolve_slots` both refuse ANY environment-bearing sample at 1 slot by
        # construction — but nothing tied `environment_reference_sizes` to
        # `references_per_sample >= 2` at config load, so a 1-slot config with environment sizes
        # declared passed load, and `h3_reference_pairing_domain` priced a domain containing
        # environment-only pairs the runtime can never produce. Message text matches
        # `resolve_reference_slots`' own ValueError (h3_ref.py) verbatim so the local and the
        # runtime refusal read identically.
        if self.environment_reference_sizes and self.references_per_sample < 2:
            raise ValueError(
                f"invalid references_per_sample {self.references_per_sample}: with an environment "
                f"reference present there is no character slot left. The environment reference "
                f"SUBSTITUTES for the LAST character slot — it is never appended — so at least 2 "
                f"slots are needed for an environment-bearing sample. "
                f"h3.environment_reference_sizes has {len(self.environment_reference_sizes)} "
                f"entry(ies) declared; remove them, or set references_per_sample: "
                f"{H3_PHASE10_REFERENCES_PER_SAMPLE}."
            )
        return self


class QwenEditRenderInput(_Base):
    """One HELD-OUT control input for the §8 render grid: its images and its A/B prompts travel TOGETHER.

    An OBJECT, for the ``ValidationSample`` / ``ConditioningItem`` reason (D-6-ITEMS) and one more
    that is specific to this grid. §8's read is the A-vs-B delta at a fixed checkpoint — (A) the
    subject withheld from the prompt, (B) the subject named — so a mis-pairing does not degrade the
    measurement, it INVERTS it: the trace-vs-reinterpret verdict gets attributed to the adapter when
    it belongs to the prompt. Parallel ``images`` / ``prompt_a`` / ``prompt_b`` lists can desync
    across a config edit and produce exactly that, at a grid that looks perfectly ordinary.

    The field names are the reader's, not this file's preference: ``modal/fns.py::qwen_edit_sample``
    and ``modal/entrypoint.py::_qwen_edit_config_gaps`` both reach for ``id`` / ``images`` /
    ``prompts`` / ``label`` by ATTRIBUTE (``getattr(entry, "images", ())``), and
    ``inference/qwen_edit_layout.QwenEditHeldOutInput`` consumes the same four. Nothing translates
    between the config and the planner, which is the property that keeps a rename from producing a
    config the entrypoint accepts and the container refuses.
    """

    id: str = Field(
        ...,
        min_length=1,
        description="Stable id for this held-out input. Load-bearing TWICE: it is one slot of the "
        "render key's control axis, and it is the stem of every file this input renders — so two "
        "inputs sharing an id overwrite each other inside one render directory and the grid shows "
        "one input's pixels twice under two labels.",
    )
    images: tuple[str, ...] = Field(
        ...,
        min_length=1,
        description="The control images for this input, one per control slot, IN SLOT ORDER. "
        "POSITIONAL: image i fills slot i, which is what the prompt's ctrl_img_{i+1} addresses. "
        "Relative paths resolve under the dataset Volume mount; an absolute path is accepted as-is "
        "(the h3_sample treatment of data.metadata_path). The count must equal "
        "qwen_edit.control_slots — enforced by QwenEditConfig._check_render_input_slot_count, where "
        "both values are visible, and mirrored by the entrypoint gap check and the container.",
    )
    prompts: dict[str, str] = Field(
        ...,
        description="Mode id -> prompt text, for EVERY mode in "
        "inference/qwen_edit_layout.QWEN_EDIT_PROMPT_MODES (a_style, b_content). Keyed by mode id "
        "rather than carried as two fields so that tuple stays the single place a mode is declared.",
    )
    label: str | None = Field(
        default=None,
        description="Optional row header an operator reads in the gallery. Defaults to the id.",
    )

    @field_validator("images")
    @classmethod
    def _check_images(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        # WR-09: a relative path is joined onto the dataset mount, so '..' escapes it. Absolute is
        # deliberately allowed (the reader tests is_absolute() and honours it) — silently resolving
        # an absolute path under the mount would 404 for a reason nobody could read.
        for raw in v:
            if not str(raw).strip():
                raise ValueError(
                    "qwen_edit.render_inputs[].images carries an empty path. Every control slot "
                    "names a real file; a blank entry would fill slot i with nothing and shift "
                    "every later image one slot left, rendering the WRONG request under the right "
                    "label."
                )
            if ".." in Path(str(raw)).parts:
                raise ValueError(
                    f"qwen_edit.render_inputs[].images entry {raw!r} contains '..'. Relative "
                    "control paths are joined onto the dataset Volume mount, and pathlib join "
                    "semantics let '..' escape it."
                )
        return v

    @field_validator("prompts")
    @classmethod
    def _check_prompts(cls, v: dict[str, str]) -> dict[str, str]:
        # Function-local: config must not take a module-scope dependency on the inference tier, and
        # this keeps QWEN_EDIT_PROMPT_MODES the single declaration site rather than re-typing the
        # ids here. qwen_edit_layout is stdlib-only at module scope, so this costs nothing.
        from signet_trainer.inference.qwen_edit_layout import (  # noqa: PLC0415
            QWEN_EDIT_PROMPT_MODES,
        )

        expected = {mode.id for mode in QWEN_EDIT_PROMPT_MODES}
        missing = sorted(expected - {str(k) for k in v})
        if missing:
            raise ValueError(
                f"qwen_edit.render_inputs[].prompts has no prompt for mode(s) {missing}. §8 renders "
                f"every held-out input under BOTH modes side by side and the A-vs-B delta IS the "
                f"measurement; with one half absent the delta gets read as an adapter property. "
                f"Expected keys: {sorted(expected)}."
            )
        unknown = sorted({str(k) for k in v} - expected)
        if unknown:
            raise ValueError(
                f"qwen_edit.render_inputs[].prompts carries unknown mode id(s) {unknown}. The modes "
                f"are declared once, in inference/qwen_edit_layout.QWEN_EDIT_PROMPT_MODES: "
                f"{sorted(expected)}. An unknown key is silently never rendered."
            )
        blank = sorted(k for k, text in v.items() if not str(text).strip())
        if blank:
            raise ValueError(
                f"qwen_edit.render_inputs[].prompts is blank for mode(s) {blank}. A blank cell is "
                f"not a render with less text — the grid prints it as an em dash and the A/B "
                f"comparison it belongs to cannot be read."
            )
        return v


class QwenEditConfig(_Base):
    """Qwen-Image-Edit-2511 tunables — family #3, the chained-edit family.

    Same doctrine as ``H3Config``: D-NOHARDCODE, so none of these may ever be a literal in code —
    each one is documented, defaulted to the decided value, and fail-fast validated on CPU BEFORE
    any GPU is touched. Only meaningful when ``model.family == 'qwen_edit'``; ``SignetConfig``
    carries the bidirectional lean field-split REVERSE guard that rejects a non-default value under
    any other family, so this block can never be silently ignored.

    ⚠ One structural difference from ``H3Config`` worth reading before trusting a number here. H3's
    budget triple (``gpu_usable_gib`` / ``resident_gib`` / ``mib_per_packed_row``) is MEASURED, so
    H3 can DERIVE a packed-row ceiling and refuse an over-budget geometry. **No equivalent
    measurement exists for Qwen-Image-Edit on any card in this program.** ``max_packed_rows``
    therefore defaults to ``0`` = ceiling DISABLED, the row layout is computed and reported but
    nothing is refused, and the dry-run banner is required to say ``ceiling=DISABLED (unmeasured)``
    in that state. Synthesising a plausible ceiling from H3's A100 numbers would be a different
    model with a different row width and different resident weights — i.e. a guess wearing a
    measurement's clothes. When someone measures the real OOM boundary they set the integer and the
    refusal turns on.

    Deliberately NOT fields here: any qfloat8 / quantization switch, and any "which stage runs"
    mode knob. The house recipe locks the quantization (``qfloat8`` model + text encoder) the same
    way it locks the optimizer, and a recipe block must never be able to change a Modal function's
    OPERATIONAL mode (the ``arch_smoke_only`` precedent on ``H3Config``).
    """

    control_slots: int = Field(
        default=QWEN_EDIT_MAX_CONTROL_SLOTS,
        ge=1,
        le=QWEN_EDIT_MAX_CONTROL_SLOTS,
        description="How many control-image slots every sample carries. The cap is ai-toolkit's: "
        "its prompt template exposes ctrl_img_1..3 and nothing beyond "
        "(qwen_image_edit_plus.py:105-122). The count is FIXED, not per-sample — a sample with "
        "fewer real control images is blank-padded to this many slots (see blank_slot_fill), so "
        "the packed sequence length is a constant of the config rather than a property of the row. "
        "A variable-length sequence would make the row budget a distribution instead of a number, "
        "and the entire point of pricing at config load is that the answer is one integer.",
    )
    control_dirs: tuple[str, ...] = Field(
        default=(),
        description="The ORDERED control-image directories, one per slot, relative to the "
        "manifest's parent. POSITIONAL and never inferred: directory i fills slot i, which is "
        "exactly what a caption's `ctrl_img_{i+1}` refers to. A guessed convention (alphabetical, "
        "say) would re-point every caption's references and train each sample against a request "
        "nobody wrote — silently, and at an ordinary-looking loss. So there is no default order; "
        "`modal/entrypoint.py::_qwen_edit_config_gaps` refuses the dispatch when this is empty. "
        "For the embe dataset the two entries are ('refs_a', 'refs_b'), matching the two "
        "`control_path` entries of the production ai-toolkit config that trained it.",
    )
    blank_slots: tuple[int, ...] = Field(
        default=(),
        description="Zero-based slot indices that carry NO source directory and are blank-filled "
        "on every sample (see blank_slot_fill). Declared rather than derived so that 'this slot is "
        "deliberately empty' is distinguishable from 'a directory is missing', which is the "
        "difference between a designed dataset and a broken one. Must not overlap the positions "
        "covered by control_dirs, and the two together must account for exactly control_slots.",
    )
    blank_slot_fill: Literal["black", "white", "gray"] = Field(
        default="black",
        description="Which synthetic image fills a control slot that has no real image for this "
        "sample. A DECLARED choice rather than an implicit zero-tensor, because the fill is a "
        "visual input the adapter sees on every padded row and 'black' vs 'gray' is not a "
        "cosmetic difference to a VAE.",
    )
    control_area_px: int = Field(
        default=QWEN_EDIT_VAE_IMAGE_SIZE,
        ge=1024,
        description="Pixel-AREA budget each control image is fitted to before the VAE encodes it "
        "(channel B). TRANSCRIBED, not chosen: diffusers' "
        "pipeline_qwenimage_edit_plus.py:67 VAE_IMAGE_SIZE = 1024*1024. An arbitrarily-sized "
        "control image is resized to this budget, so slot cost does not vary with source "
        "resolution — which is exactly why the packed length is knowable at config load.",
    )
    condition_area_px: int = Field(
        default=QWEN_EDIT_CONDITION_IMAGE_SIZE,
        ge=1024,
        description="Pixel-AREA budget each control image is fitted to for the Qwen2.5-VL text "
        "encoder (channel A). TRANSCRIBED: pipeline_qwenimage_edit_plus.py:66 "
        "CONDITION_IMAGE_SIZE = 384*384. ⚠ The SAME control image goes down BOTH channels at "
        "DIFFERENT sizes — ai-toolkit's encode_control_in_text_embeddings is True "
        "(qwen_image_edit_plus.py:66), so the VL encoder sees a 384x384-budget copy while the VAE "
        "sees a 1024x1024-budget copy. Conflating the two budgets is the easy mistake here.",
    )
    prompt_tokens_estimate: int = Field(
        default=256,
        ge=1,
        description="Token budget the packed-row layout assumes for the caption. An ESTIMATE used "
        "ONLY for the layout/budget arithmetic — it is never the real tokenization, which happens "
        "Modal-side against the actual Qwen2.5-VL encoder. Mirrors H3Config.prompt_tokens_estimate.",
    )
    text_embed_dim: int = Field(
        default=3584,
        ge=1,
        description="[UNVERIFIED] Width of a Qwen2.5-VL text embedding, used ONLY as a synthetic "
        "shape in the zero-GPU dry-run. The TRUE value is ``txt_in.in_features`` in the live "
        "checkpoint, and the measured ground truth this family was specified from enumerates the "
        "60 transformer blocks but NOT txt_in's shape — so this number is carried as a declared "
        "assumption, not a fact. The weight-loading pass MUST assert it against the real txt_in and "
        "correct it here if it differs; nothing downstream may treat it as measured until then.",
    )
    rank_alpha_lock: int | None = Field(
        default=42,
        ge=2,
        description="The rank == alpha value locked across every round of a chain "
        "(QWEN-CHAINED-EDIT-METHOD.md: only dataset / name / steps change between rounds). "
        "Machine-checked at config load rather than remembered, because lora_A/lora_B are "
        "RANK-SHAPED: change the rank mid-chain and no later round can warm-start from an earlier "
        "one, and a published primer becomes unloadable. ``null`` is the deliberate exit from the "
        "chain — it still requires rank == alpha (PEFT scale 1.0) and then FORBIDS "
        "training.init_adapter_path.",
    )
    max_packed_rows: int = Field(
        default=0,
        ge=0,
        description="Packed-row ceiling for the refusal check. ``0`` = ceiling DISABLED, which is "
        "the honest default: no MiB-per-row figure has been MEASURED for Qwen-Image-Edit on any "
        "card in this program, and H3's measured triple prices a different model at a different "
        "row width. With 0 the layout is still computed and printed — it is simply not used to "
        "refuse anything, and the banner must say so. Set the integer once the real OOM boundary "
        "is measured; the refusal turns on with it.",
    )
    caption_dropout_rate: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="P(replace this sample's caption with the empty string for one step) — "
        "unconditional-branch regularization. ZERO FOOTPRINT in signet today (no consumer exists "
        "yet), declared here rather than on ``data``/``training`` because a shared block is exactly "
        "what gets SILENTLY IGNORED under a family that has no consumer, and LTX has none. If LTX "
        "ever gains one, this field PROMOTES to ``data`` in the same commit as its LTX consumer — "
        "never before. See the cache_text_embeddings cross-check: a non-zero rate under caching is "
        "refused rather than silently trained at 0.",
    )
    cache_text_embeddings: bool = Field(
        default=True,
        description="Pre-compute and cache the Qwen2.5-VL text embeddings instead of encoding live "
        "each step. Effectively REQUIRED at >= 2 control slots: ai-toolkit's multi-slot path reads "
        "only the cached batch.control_tensor (SDTrainer.py:1509-1510), so signet mirrors the "
        "requirement rather than inventing a live multi-slot encode it has never run. "
        "⚠ NARROWER THAN ITS NAME, and flagged rather than quietly left: its ONLY runtime consumer "
        "is the re-encode SKIP in qwen_edit_preprocess (modal/fns.py:5560). Setting it false does "
        "NOT switch training to live text encoding — training always reads the precomputed "
        "conditions — so it cannot be used to enable caption dropout. It is a preprocess knob "
        "wearing a training-shaped name; either give it a training-side consumer or retire it "
        "(deliberately not retired here: shipped configs set it, and removing a field under "
        "extra='forbid' breaks them at load).",
    )
    control_cache_key_mode: Literal["path", "content"] = Field(
        default="content",
        description="What the control-image cache key hashes. ⚠ 'path' reproduces ai-toolkit "
        "BIT-FOR-BIT and that is the ONLY reason it exists: ai-toolkit hashes the control PATH "
        "STRING (dataloader_mixins.py:1971-1984), so overwriting a control file IN PLACE reuses a "
        "STALE VL embedding — and overwriting control images in place is precisely the chained-edit "
        "workflow this family is for. 'content' (the default) hashes the file BYTES and is correct "
        "for any chain; choose 'path' only when bug-compatibility with ai-toolkit is the goal.",
    )

    timestep_weighting: bool = Field(
        default=True,
        description="TRUE (the default) = the locked recipe: the loss is weighted by the bsmntw "
        "bell curve that ai-toolkit actually trains under. FALSE is the unweighted-loss ABLATION, "
        "pinning the weight at 1.0. Exposed as a config field because "
        "build_qwen_edit_step_fn's own docstring says the ablation should be 'stated explicitly in "
        "a config rather than achieved by deleting a line' — and until this field existed there was "
        "no YAML key for it, so the only route was editing train/qwen_edit_step.py or modal/fns.py: "
        "an untracked source edit driving a metered A100, producing an adapter attributable to no "
        "config on disk. Changing this makes a run diverge from every proven house chain; the "
        "DECISION-LOG entry is the point of it being a field.",
    )

    # ── the §8 RENDER request. Read only under mode 'sample'; empty is legal for the other modes ──
    # These two are the config surface of a sampler that already landed (feat/qwen_edit e132b30):
    # ``modal/fns.py::qwen_edit_sample`` and ``modal/entrypoint.py::_qwen_edit_config_gaps`` both
    # read them through tolerant ``getattr(..., default)`` so the stage could land before its schema
    # did. Under ``extra="forbid"`` that tolerance is not a soft landing — until the fields exist
    # here, a YAML declaring them is REJECTED at load, so the render cannot be configured at all.
    # Defaulting empty (rather than required) is deliberate: preprocess and train configs are legal
    # without a render request, and ``_qwen_edit_config_gaps`` owns the per-MODE refusal.
    render_checkpoint_band: tuple[str, ...] = Field(
        default=(),
        description="The ordered band-member checkpoint DIRECTORY NAMES under <output_dir>/ — H3's "
        "render_checkpoint_name pin made PLURAL, because on this family the deliverable is a band, "
        "not a winner (§8: 'checkpoint selection = a band, not a winner'). Never a path, and never "
        "left to CheckpointManager.find_latest(): the render directory is keyed on the render's "
        "identity and the checkpoint name is part of that key, so against a live run every "
        "re-dispatch would resolve a different adapter, land in a fresh directory and resume "
        "nothing (H3's D-10-DEF-19). Empty is legal here and refused per-mode by the entrypoint.",
    )
    render_inputs: tuple[QwenEditRenderInput, ...] = Field(
        default=(),
        description="The held-out control inputs, each carrying its ordered per-slot images and its "
        "A/B prompt pair. Neither half can be borrowed from what already exists: control_dirs names "
        "the TRAINING controls (a different question than a held-out probe), and validation.prompts "
        "is a flat list that cannot say which entry is A, which is B, or which input either belongs "
        "to. Empty is legal here and refused per-mode by the entrypoint.",
    )

    @field_validator("render_checkpoint_band")
    @classmethod
    def _check_render_checkpoint_band(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        # A NAME per member, never a path — the WR-09 pathlib-join contract every operator-authored
        # path in this schema obeys: ``ckpt_root / <value>`` with an absolute value REPLACES the
        # Volume prefix and '..' escapes the mount. CheckpointBand.__post_init__ already refuses an
        # empty band and a repeated member; it does NOT inspect path shape, and it runs in the
        # container. This runs at config load, on a laptop, for free.
        for name in v:
            if not str(name).strip():
                raise ValueError(
                    "qwen_edit.render_checkpoint_band carries an empty member name. Each member is "
                    "a checkpoint directory under <output_dir>/ and is part of the render key."
                )
            if name != Path(name).name or name in {".", ".."}:
                raise ValueError(
                    f"qwen_edit.render_checkpoint_band member {name!r} must be a bare directory "
                    "NAME under CHECKPOINTS_DIR/<output_dir> (e.g. "
                    "'checkpoint-step-00250-loss-0.0194'), never a path. pathlib join semantics let "
                    "an absolute value replace the Volume prefix and '..' escape it."
                )
        return v

    @field_validator("render_inputs")
    @classmethod
    def _check_render_input_ids(
        cls, v: tuple[QwenEditRenderInput, ...]
    ) -> tuple[QwenEditRenderInput, ...]:
        # The one refusal NOTHING else can make. QwenEditHeldOutInput validates an input in
        # isolation and cannot see its siblings; _qwen_edit_config_gaps checks presence and image
        # COUNT but not identity; qwen_edit_sample mirrors those two. So a duplicated id survives
        # every existing gate — and because the id is the file stem AND a slot of the render key,
        # the duplicate does not collide loudly: the second input silently overwrites the first
        # inside one render directory, and the gallery shows one input's pixels under two labels.
        seen: dict[str, int] = {}
        for i, entry in enumerate(v):
            key = str(entry.id)
            if key in seen:
                raise ValueError(
                    f"qwen_edit.render_inputs[{i}].id is {key!r}, already used by entry "
                    f"[{seen[key]}]. The id is the stem of every file an input renders and one slot "
                    f"of the render key's control axis, so two inputs sharing it write the SAME "
                    f"filenames into the SAME render directory — the later silently overwrites the "
                    f"earlier and the grid shows one input twice under two labels."
                )
            seen[key] = i
        return v

    @model_validator(mode="after")
    def _check_render_input_slot_count(self) -> "QwenEditConfig":
        """Every held-out input must name EXACTLY ``control_slots`` images, in slot order.

        Separate from ``_check_control_slot_coverage`` rather than folded into it, because that one
        early-returns when neither ``control_dirs`` nor ``blank_slots`` is declared — which is
        precisely the shape of a ``sample`` config. Folding this in would make it dead code in the
        only mode that reads these fields.

        A short list does not render a smaller grid: the mapping is positional, image i fills slot
        i, so a missing entry re-points what every later ``ctrl_img_{i+1}`` addresses and the render
        answers a request nobody wrote — under the right label, at an ordinary-looking grid.
        """
        for i, entry in enumerate(self.render_inputs):
            if len(entry.images) != self.control_slots:
                raise ValueError(
                    f"qwen_edit.render_inputs[{i}] ({entry.id!r}) declares {len(entry.images)} "
                    f"control image(s) but qwen_edit.control_slots is {self.control_slots}. The "
                    f"mapping is POSITIONAL — image i fills slot i, which is what the prompt's "
                    f"ctrl_img_{{i+1}} addresses — so a short list does not render a smaller grid, "
                    f"it renders the WRONG request under the right label."
                )
        return self

    @model_validator(mode="after")
    def _check_control_slot_coverage(self) -> "QwenEditConfig":
        """``control_dirs`` + ``blank_slots`` must account for EXACTLY ``control_slots``, disjointly.

        Refused at config load rather than in the container, because every failure mode here is
        silent-and-plausible rather than loud. Too few directories and slot N is filled by whatever
        the resolver reaches for next; an overlap and one directory's images are discarded in favour
        of a blank fill; a duplicate index and a slot is written twice. All three produce a run that
        trains happily against control images the captions do not describe, at an ordinary loss, and
        the adapter is wrong in a way no metric shows.

        Empty ``control_dirs`` is allowed HERE — ``modal/entrypoint.py::_qwen_edit_config_gaps``
        owns that refusal, and it is per-MODE (a ``sample`` run needs no manifest-relative control
        directories). Splitting it this way keeps a dry-run honest for configs that are legal for
        one mode and not another.
        """
        if not self.control_dirs and not self.blank_slots:
            return self  # nothing declared yet; the per-mode gap check owns this case.

        overlap = sorted(set(self.blank_slots) & set(range(len(self.control_dirs))))
        if overlap:
            raise ValueError(
                f"qwen_edit.blank_slots {list(self.blank_slots)} overlaps the positions covered by "
                f"control_dirs (0..{len(self.control_dirs) - 1}) at {overlap}: slot(s) {overlap} "
                f"are declared BOTH as a real control directory and as deliberately blank. The "
                f"mapping is positional — directory i fills slot i — so this is ambiguous rather "
                f"than merely redundant."
            )

        if len(set(self.blank_slots)) != len(self.blank_slots):
            raise ValueError(
                f"qwen_edit.blank_slots {list(self.blank_slots)} contains a duplicate index. Each "
                f"slot is filled exactly once."
            )

        out_of_range = sorted(i for i in self.blank_slots if not 0 <= i < self.control_slots)
        if out_of_range:
            raise ValueError(
                f"qwen_edit.blank_slots {list(self.blank_slots)} carries index(es) {out_of_range} "
                f"outside 0..{self.control_slots - 1} (control_slots={self.control_slots})."
            )

        covered = len(self.control_dirs) + len(self.blank_slots)
        if covered != self.control_slots:
            raise ValueError(
                f"qwen_edit control slots are under/over-declared: {len(self.control_dirs)} "
                f"control_dirs + {len(self.blank_slots)} blank_slots = {covered}, but "
                f"control_slots is {self.control_slots}. Every slot must be accounted for exactly "
                f"once — the packed sequence length is a constant of the config "
                f"({self.control_slots} slots x its per-slot rows), so an unaccounted slot changes "
                f"the priced row budget without changing the price."
            )
        return self


# --------------------------------------------------------------------------------------------------
# signet-owned blocks (layered above the embedded LTX data).
# --------------------------------------------------------------------------------------------------


class QwenImageConfig(_Base):
    """Family #5 (base Qwen-Image T2I) recipe block. UNVALIDATED-ON-WEIGHTS family — see
    ``conditioning/qwen_image.py``.

    The ``QwenEditConfig`` doctrine unchanged: every field defaulted so every other family's config
    loads byte-identically; only meaningful under ``model.family == 'qwen_image'``; the REVERSE
    guard in ``_cross_field_checks`` rejects a non-default value under any other family.

    What is DELIBERATELY absent, because absence is the design:

    * **No control fields** — this family has no conditioning mechanism at all. img2img and
      multi-image in-context are ``qwen_edit`` (1..3 control slots); T2I is this block.
    * **No ``rank_alpha_lock``** — qwen_image is the PRIME stage of the chained-edit method, and
      the prime varies rank by purpose (METHOD §3.1). The lock is a property of a CHAIN and is
      declared where the chain runs (``qwen_edit.rank_alpha_lock``).
    * **No render fields** — the sample/render arm is deferred; ``mode: sample`` is fenced at the
      entrypoint. Band reading happens through the proven local diffusers path meanwhile.
    """

    render_output_dir: str | None = Field(
        default=None,
        description="Where a qwen_image render lands: CHECKPOINTS_DIR/<render_output_dir>/samples_"
        "qwen_image. None (the default) means under <output_dir>, next to the checkpoints the band "
        "names. The band ALWAYS resolves under <output_dir>; this only moves the cells. It exists "
        "because cells are skipped by filename (tag + prompt slug) and the filename does not encode "
        "the base model, the negative prompt, cfg or steps — so re-rendering the same adapters on a "
        "different base into the default directory would skip every cell as already rendered.",
    )
    prompt_tokens_estimate: int = Field(
        default=256,
        ge=1,
        description="Token budget the packed-row layout assumes for the caption. An ESTIMATE used "
        "ONLY for layout/budget arithmetic — never the real tokenization. Mirrors "
        "QwenEditConfig.prompt_tokens_estimate.",
    )
    text_embed_dim: int = Field(
        default=3584,
        ge=1,
        description="[UNVERIFIED] Width of a Qwen2.5-VL text embedding, used ONLY as a synthetic "
        "shape in the zero-GPU dry-run — same encoder, same caveat, same correction duty as "
        "QwenEditConfig.text_embed_dim: the weight-loading pass MUST assert it against the real "
        "txt_in and correct it here if it differs.",
    )
    max_packed_rows: int = Field(
        default=0,
        ge=0,
        description="Packed-row ceiling for the refusal check. 0 = ceiling DISABLED — the honest "
        "default: no MiB-per-row figure has been MEASURED for base Qwen-Image on any card in this "
        "program (QwenEditConfig.max_packed_rows states the same for Edit). The layout is still "
        "computed and printed; nothing is refused until someone measures the real OOM boundary "
        "and sets the integer.",
    )
    render_checkpoint_band: tuple[str, ...] = Field(
        default=(),
        description="Ordered band-member checkpoint DIRECTORY NAMES under <output_dir>/ for the "
        "sample arm — the qwen_edit field of the same name, for T2I. Never a path, and never left "
        "to CheckpointManager.find_latest(): the render dir is keyed on the render's identity and "
        "the checkpoint name is part of that key, so against a live run every re-dispatch would "
        "resolve a different adapter and resume nothing (H3's D-10-DEF-19). Empty is legal (a "
        "train or preprocess config needs no render request) and refused per-mode by the "
        "entrypoint. An empty band with mode: sample renders the BASE row only, which is a "
        "legitimate request — it is the no-LoRA control every grid is read against.",
    )
    caption_dropout_rate: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="P(swap this sample's caption for the encoded EMPTY caption for one step) — "
        "unconditional-branch regularization, the linnea-precedent knob (house method: the only "
        "character run in the evidence base used 0.25). DIVERGES from qwen_edit, where a "
        "non-zero rate is REFUSED outright: on THIS family the preprocess arm caches the encoded "
        "empty caption alongside the real ones, so the per-step swap has a real cached operand — "
        "and QwenImageStrategy._text raises loudly if it is absent rather than training silently "
        "at rate 0 (the ai-toolkit failure mode the qwen_edit refusal exists to kill).",
    )
    cache_text_embeddings: bool = Field(
        default=True,
        description="Pre-compute and cache the text embeddings. Same NARROWER-THAN-ITS-NAME "
        "caveat as QwenEditConfig.cache_text_embeddings: its only runtime consumer is the "
        "re-encode SKIP in the preprocess arm; training always reads the precomputed conditions.",
    )
    timestep_weighting: bool = Field(
        default=True,
        description="TRUE (the default) = the locked recipe: the loss is weighted by the bsmntw "
        "bell curve ai-toolkit actually trains under (the Bruno prime trained under exactly "
        "this). FALSE is the unweighted-loss ABLATION, pinning the weight at 1.0 — stated in a "
        "config rather than achieved by deleting a line.",
    )


class TrainingConfig(_Base):
    """The locked LTX-2.3 LoRA recipe, carried as DATA (03-CONTEXT §Optimizer + LoRA config).

    The prior production project's validated enochiatron-ancestor recipe (``<prior-project>/_train/ltx/r1_config.yaml``)
    with the operator's two deliberate deviations — cosine-with-min-lr (vs the precedent's effective constant)
    and rank/alpha 64 (vs the precedent's 42). The cosine ``min_lr_ratio`` / ``warmup_steps`` come from the
    flimmer template. These are plain hyperparameters consumed Modal-side by ``train/loop.py``
    (Plan 03-04); NO ``import modal``/``ltx_*`` here (Anti-Pattern 6).
    """

    learning_rate: float = Field(default=5e-5, gt=0.0, description="5e-5 beat 1e-4 in the prior project's A/B.")
    weight_decay: float = Field(default=0.01, ge=0.0)
    # NEVER Prodigy — banned in the precedent config (breaks on differential-LR); LTX is single-stream.
    optimizer: str = Field(default="adamw8bit")
    betas: tuple[float, float] = Field(default=(0.9, 0.999))
    eps: float = Field(default=1e-8, gt=0.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    # Run-specific knob (no default): the first metered run is a tiny correctness overfit — a handful
    # of steps on 1-2 clips (D-RUN-1). Every real run must state its own step budget.
    max_steps: int = Field(..., ge=1, description="Run-specific total training steps (D-RUN-1).")
    gradient_accumulation_steps: int = Field(default=1, ge=1)
    # 0.30 = the precedent's standing 'sharper detail' choice (0.10 was the less-preferred std chain).
    uniform_prob: float = Field(default=0.30, ge=0.0, le=1.0)
    # Issue #13 (P10-0c erosion probe, step 2 of the sanctioned proposal): the shipped H3 base draw
    # is logit-normal at std=1.0, which is NOT the schedule-matched distribution the P10-0c research
    # justified (SCOPE.md:474-482 describes a uniform-index grid; h3_draw_timesteps draws
    # sigmoid(randn*std)). Two 2026-08-11 operator rulings say do NOT change the shipped default —
    # three finished 12k-step baselines (hero/tween/sequence) are built on it — so this field exists
    # ONLY to let a parallel A/B arm reach the derived std=1.7 (which reproduces the deployment
    # sigma-band figures near-exactly) without touching the default. default=1.0 is the exact value
    # h3_draw_timesteps/FlowMatchingSchedule already hardcoded, so every existing config loads and
    # trains byte-identically. qwen_edit's step path draws from ai-toolkit's discrete uniform grid
    # and never consumes this (qwen_edit_step.py's DIVERGE note) — see the reverse guard in
    # SignetConfig._cross_field_checks that refuses a non-default value under that family, so a
    # setting that would be silently ignored dies at config load instead (the #20 defect class).
    timestep_std: float = Field(
        default=1.0,
        gt=0.0,
        description="[Issue #13, P10-0c erosion probe step 2] logit-normal std for the base "
        "timestep draw, BEFORE the exponential/shift reparameterization. 1.0 is the exact value "
        "h3_draw_timesteps/FlowMatchingSchedule already hardcoded, so every existing config trains "
        "byte-identically. Exists to let a parallel A/B arm reach the derived std=1.7 (reproduces "
        "the H3 deployment sigma-band figures near-exactly) WITHOUT changing the default — two "
        "2026-08-11 operator rulings forbid disturbing the three finished 12k-step baselines. "
        "Refused under model.family == 'qwen_edit', whose step path never consumes a "
        "std-bearing schedule (see SignetConfig._cross_field_checks).",
    )
    scheduler: Literal["constant", "cosine_with_min_lr"] = Field(
        default="cosine_with_min_lr",
        description="LR schedule built by train/loop.build_scheduler — 'constant' holds the peak LR "
        "after warmup; 'cosine_with_min_lr' decays to min_lr_ratio. A Literal since 2026-09-03: the "
        "field was a bare str and build_scheduler never read it, so every 'constant' config in the "
        "tree (all four Bruno v9 stages included) silently ran the cosine arm to a 1% floor. The two "
        "legal names are single-sourced with loop.SCHEDULERS.",
    )
    min_lr_ratio: float = Field(default=0.01, ge=0.0, le=1.0, description="flimmer template (source 0.1).")
    warmup_steps: int = Field(default=0, ge=0, description="flimmer template (source min(50, total//10)).")
    checkpoint_every: int = Field(default=200, ge=1, description="~200-step checkpoint + sample cadence.")
    mixed_precision: str = Field(default="bf16")
    gradient_checkpointing: bool = Field(default=True, description="GC ON, before LoRA inject (TRAIN-06).")
    seed: int = Field(default=42)
    # D-9-CHAINED — chained warm-restart source. Volume-relative like frozen_adapter_path (T-07-02).
    init_adapter_path: str | None = Field(
        default=None,
        description="[D-9-CHAINED] Volume-relative path to a PRIOR round's final adapter dir; at "
        "COLD START only (no in-dir checkpoint) the trainable adapter is warm-started from it with a "
        "FRESH optimizer at step 0. Routed through validate_volume_relative_path (T-07-02). None = no "
        "chaining. Ignored when an in-dir checkpoint exists (same-dir resume wins).",
    )
    # D-9-RECIPE gap-fill — bounded checkpoint retention (CheckpointManager keep_n); precedent used 25.
    keep_checkpoints: int | None = Field(
        default=None,
        ge=1,
        description="[D-9-RECIPE gap-fill] Prune to the N most-recent checkpoints after each save "
        "(CheckpointManager keep_n). None = unbounded (current behavior). The prior project used 25.",
    )
    # ---- Phase 09.1 infra-hardening — in-loop liveness watchdog (config-first; AUDIT #11).
    # D-NOHARDCODE: the watchdog threshold is a documented, defaulted config field, never a code
    # literal. Consumer logic lands in Wave-2 plan 09.1-05; these are the interface-first contracts.
    checkpoint_expected_minutes: float | None = Field(
        default=None,
        gt=0.0,
        description="[AUDIT-#11] Expected wall-clock minutes per checkpoint_every interval; enables "
        "the in-loop training liveness watchdog. None = watchdog OFF (byte-identical current "
        "behavior — matches the keep_checkpoints None-default precedent). Consumed by 09.1-05.",
    )
    checkpoint_stall_multiplier: float = Field(
        default=2.5,
        gt=0.0,
        description="[AUDIT-#11] Watchdog K — the stall threshold is "
        "checkpoint_expected_minutes * checkpoint_stall_multiplier; inert while "
        "checkpoint_expected_minutes is None. 2.5x the cadence per the time-gate house rule. "
        "Consumed by 09.1-05 (no consumer logic here).",
    )

    @model_validator(mode="after")
    def _check_chain_and_retention(self) -> "TrainingConfig":
        # WR-04 / T-07-02: enforce the Volume-relative contract on init_adapter_path AT CONFIG LOAD —
        # reject absolute paths and '..' escapes PRE-approval (same shape as frozen_adapter_path), so a
        # bad chained-round path can never reach a metered dispatch. Only when set (None = no chaining).
        if self.init_adapter_path is not None:
            validate_volume_relative_path(self.init_adapter_path, field="init_adapter_path")
        return self


class OffloadConfig(_Base):
    """OFFL-01/02 block-swap offloader field — baseline-first ``blocks_to_swap=0`` (D-OFF-1).

    The first LoRA trains with NO block-swap (enochiatron shipped its 22B LoRA on one
    A100-80GB without a confirmed offloader). The harvested ``offload/block_swap.py`` is
    UNVALIDATED reference code; ``0`` keeps it constructed-but-inert until VRAM forces A/B.
    """

    blocks_to_swap: int = Field(
        default=0,
        ge=0,
        description="0 = no block-swap (baseline; D-OFF-1). >0 harvested-but-UNVALIDATED on LTX. "
        "family wan + wan_engine musubi + wan_generation '2.2': passed straight through as "
        "musubi's own --blocks_to_swap (the reference offloader, NOT signet's "
        "offload/block_swap.py) — the one path where the value is known to do something.",
    )


class AudioConfig(_Base):
    """Audio modality block (Phase 9, GATE-SPEC-inpaint-a2v rev 2 item 2 — modality-extensible).

    signet is video-first but NOT video-ONLY (CLAUDE.md: "Do NOT hardcode video-only … the harness
    must stay modality-extensible"). This block carries the audio-modality knobs the audio-to-video
    (a2v) mode needs, config-first (D-NOHARDCODE): every field documented, and a lean field-split on
    ``SignetConfig`` rejects a non-default value under any non-a2v mode (no silently-ignored block).

    In a2v the audio is the DRIVING input (frozen conditioning), NOT a generated output — hence
    ``is_generated: false`` and ``generate_audio: false``. Both are reserved defaults today (the
    generated-audio path is out of scope); they exist so the modality's role is config-visible rather
    than an implicit assumption, and so a future generated-audio mode has a declared surface.
    """

    is_generated: bool = Field(
        default=False,
        description="Whether audio is a GENERATED modality. a2v drives video FROM audio, so audio is "
        "the INPUT (frozen conditioning), never generated -> False. Reserved default (a "
        "generated-audio mode is out of scope); flipping it is only meaningful under a future "
        "audio-generating mode (lean field-split rejects a non-default value under any current mode).",
    )
    with_audio: bool = Field(
        default=False,
        description="Whether the canonical `--mode preprocess` encode extracts + encodes audio to "
        "``audio_latents/`` (upstream process_dataset with_audio flag; it EXISTS at signet's pinned "
        "SHA d6053703). Required True for an a2v run so the audio latents the A2VStrategy reads "
        "actually get encoded — the SignetConfig cross-field guard fail-fasts an a2v config that "
        "leaves it False (no silent audio-skip). Default False keeps every non-a2v encode "
        "byte-identical (audio out of scope).",
    )
    audio_latents_dir: str = Field(
        default="audio_latents",
        description="Sub-dir under preprocessed_data_root holding the per-sample AUDIO latents "
        "(mirrors the upstream process_dataset ``audio_latents/`` output; the A2VStrategy's "
        "get_data_sources reads this source). Existence is checked Modal-side where the Volume "
        "mounts, NOT locally (Pitfall 1). Only valid when conditioning.mode == 'audio_to_video'.",
    )
    generate_audio: bool = Field(
        default=False,
        description="Whether the SAMPLE path emits generated audio alongside the video. FALSE for "
        "a2v (the proof renders video DRIVEN by input audio; no audio is generated) — threaded into "
        "GenerationConfig.generate_audio=False (inference/sampler.py). Reserved default; a "
        "non-default value is rejected under any non-a2v mode (lean field-split).",
    )


class ModalConfig(_Base):
    """signet Modal block — carries the cost-estimate fields (MODL-03, enochiatron precedent).

    issue #45 PR-2 — ``est_usd`` printed before any gated launch is NO LONGER
    ``hourly_rate_usd * est_hours`` (that formula prices exactly one container life). The dispatched
    arm's decorator can grant Modal server-side retries (a preempted container re-runs on a FRESH
    life up to ``max_retries`` times, each life bounded at ``est_hours * timeout_margin``), so the
    entrypoint now prices the WORST-CASE authorized ceiling — ``hourly_rate_usd *
    (est_hours * timeout_margin) * (max_retries + 1)`` — via ``modal.cost.guardrail_check(...,
    lives=..., bounded_hours=...)`` and ``modal.retry_policy.ARM_MAX_RETRIES``. The single-life
    formula above is the special case ``max_retries == 0``.
    """

    hourly_rate_usd: float = Field(
        default=1.64,
        ge=0.0,
        description="[ASSUMED 1.64] A100-80GB $/hr guardrail constant; confirm vs live Modal pricing.",
    )
    cost_guardrail_usd: float = Field(
        default=50.0,
        ge=0.0,
        description="enochiatron precedent. NOTE (issue #45 PR-2): the guardrail now compares the "
        "honest worst-case RETRY ceiling, and a default train dispatch (2.0h @ 1.64/hr, "
        "timeout_margin 1.5, train's 10 server-side retries) prices $54.12 — over this default, so "
        "it asks instead of auto-passing. That is the honest behavior; whether the house default "
        "moves is the operator's call (shipped example configs carry their own explicit values).",
    )
    # WR-04: CPU-only modes (backup / restore / fuse) run on Modal fns with NO gpu= — the A100
    # hourly_rate_usd is the WRONG basis for their cost print, and with a large training est_hours
    # (e.g. an 18h production round) the A100 estimate could FALSELY block a near-zero-cost CPU job at the
    # guardrail. The entrypoint derives those modes' estimate from THIS CPU rate instead (config-first,
    # D-NOHARDCODE). Default ~near-zero: even at a large est_hours the CPU estimate stays well under
    # the guardrail, while the SAME cost-print + approval gate still runs (no silent free path).
    cpu_hourly_rate_usd: float = Field(
        default=0.05,
        ge=0.0,
        description="[WR-04] ~near-zero $/hr for CPU-only Modal modes (backup/restore/fuse); the "
        "entrypoint uses this instead of the A100 hourly_rate_usd so an A100 est_hours can't falsely "
        "block a CPU-cheap backup at the cost guardrail.",
    )
    # WR-01: single source of truth for the launch-cost estimate. 2.0h matches BOTH shipped example
    # YAMLs (ltx23_lora.example.yaml / bad_frames.example.yaml) and the enochiatron precedent (a
    # sub-$10, ~few-hour LoRA run -> 1.64 * 2.0 = $3.28). Keep schema default and examples in sync.
    est_hours: float = Field(default=2.0, ge=0.0)

    # ---- Phase 09.1 infra-hardening tunables (config-first; AUDIT #5 / #1). D-NOHARDCODE: every
    # new timeout/margin threshold is a documented, defaulted config field — NEVER a code literal
    # (the audit flagged hardcoded rates/timeouts as THE anti-pattern). Consumer logic lands in
    # Wave-2 plans (09.1-04 / 09.1-03); these are the interface-first contracts they READ.
    timeout_margin: float = Field(
        default=1.5,
        gt=0.0,
        description="[AUDIT-#5] Multiplier on est_hours used to DERIVE the sample/preprocess Modal "
        "function timeout at entrypoint dispatch (timeout ≈ est_hours * timeout_margin hours, applied "
        "via .with_options(timeout=...)). Keeps a wedged container from burning to the 24h ceiling; "
        "since issue #45 PR-2 this covers train() too (its bare-decorator exemption is retired). "
        "Consumed by 09.1-04 (no consumer logic here).",
    )
    # D-10-DEF-17: the entrypoint dispatches ASYNC (``.spawn()``) so the server does not cancel an
    # in-flight run when the local client disappears. This field is the BOUNDED window the client
    # still watches SYNCHRONOUSLY afterwards, via ``FunctionCall.get(timeout=...)``, so cheap early
    # aborts (arch-gate FAIL, CPU preflight, config refusal, import death) keep surfacing at the
    # console instead of silently becoming a detached failure nobody reads.
    dispatch_watch_seconds: float = Field(
        default=300.0,
        ge=0.0,
        description="[D-10-DEF-17] Seconds the gated entrypoint watches a SPAWNED (async) dispatch "
        "via FunctionCall.get(timeout=...) before disengaging and printing the FunctionCall id. "
        "⛔ EXPIRY NEVER CANCELS ANYTHING — the call is ASYNC, so the client merely stops watching "
        "and the run continues server-side. DERIVED (not chosen) from this repo's OWN measured "
        "fast-abort latencies: D-10-DEF-13 import death = seconds; D-10-DEF-14 pipeline-root failure "
        "at ModularPipeline.from_pretrained = 73 s; arch-gate / two-model-load aborts (preprocess "
        "attempts 1-2) = ~180 s; a server retry-policy refusal fires at app init, BEFORE dispatch, so "
        "this window does not bound it. 300 s is ~1.7x the slowest observed fast abort (180 s). Below "
        "~200 s the arch-gate feedback channel starts being lost; far above it the agent's lifetime "
        "is re-coupled to the run, which is the exact defect .spawn() closes. ge=0.0 so 0 is a legal "
        "'spawn and disengage immediately' (get(timeout=0) is a documented immediate poll).",
    )
    render_stall_minutes: float = Field(
        default=120.0,
        gt=0.0,
        description="[AUDIT-#1] Parallel-watcher artifact-freshness liveness gate: if no NEW committed "
        "mp4 lands on the checkpoints Volume for this many minutes, treat the DETACHED render as "
        "hung/preempted and re-dispatch. 120 ≈ 2x the measured 60-90 min render envelope (time-gate "
        "house rule). Consumed by 09.1-03 (no consumer logic here).",
    )

    # ---- OBS-01 watcher-SPOF hardening tunables (config-first; D-NOHARDCODE). The 2026-07-12
    # incident: a local watcher process died (external kill, clean log end) and silently froze the
    # grid while a healthy DETACHED run kept training — read as "inference hung." These four fields
    # are the interface-first contracts the watchers + the PowerShell supervisor READ (consumer logic
    # lands in 09.1-10, never a code literal). NONE of them re-couple to the detached render dispatch
    # (that client-kill was the AUDIT-#1 root cause) — volume_op_timeout_s is on READ-ONLY volume ops.
    volume_op_timeout_s: float = Field(
        default=120.0,
        gt=0.0,
        description="[OBS-01] Per-call timeout (seconds) for a watcher's READ-ONLY `modal volume "
        "ls/get` op so a hung modal CLI call can never wedge the single-threaded poll loop (D-OBS-4). "
        "A TimeoutExpired is caught and returned as a failed result ('no data this poll'); the loop "
        "continues. NOT applied to the detached/attached render dispatch — re-coupling a client-kill "
        "to the render is the forbidden AUDIT-#1 regression. Consumed by 09.1-10 (watchers).",
    )
    watcher_heartbeat_stall_minutes: float = Field(
        default=15.0,
        gt=0.0,
        description="[OBS-01] The supervisor kills + relaunches the watcher when its heartbeat file is "
        "older than this many minutes (D-OBS-3, WATCHER-stall — distinct from render_stall_minutes / "
        "the training stall). Set well above the poll cadence but low enough that a truly dead loop is "
        "caught fast. Consumed by 09.1-10 (watcher_supervisor.ps1).",
    )
    watcher_relaunch_backoff_seconds: float = Field(
        default=30.0,
        ge=0.0,
        description="[OBS-01] Supervisor wait (seconds) between a watcher crash-exit and its relaunch "
        "(fixed/linear backoff — Claude's discretion). ge=0 so a zero-backoff immediate relaunch is a "
        "legal config. Consumed by 09.1-10 (watcher_supervisor.ps1).",
    )
    watcher_relaunch_cap: int = Field(
        default=20,
        ge=0,
        description="[OBS-01] Max supervisor relaunches before it gives up and exits — the fork-bomb / "
        "crash-loop guard so a metered-dispatcher watcher can NEVER be auto-respawned unboundedly "
        "(bounded auto-respawn per D-OBS-1 / the threat model). Consumed by 09.1-10 "
        "(watcher_supervisor.ps1).",
    )

    # Modal secret NAMES (config-driven so each account uses its own secrets). Defaults match the
    # maintainer account's actual secret names; override per-account in YAML. These are carried as
    # DATA only (no `import modal` here — Anti-Pattern 6). The Modal app graph (app.py) reads the same
    # names via env-var overrides at MODULE-IMPORT time (SIGNET_HUGGINGFACE_SECRET_NAME /
    # SIGNET_WANDB_SECRET_NAME). WR-01: because app.py captures the names at import — before the
    # entrypoint's main() runs — a non-default account MUST export those env vars IN THE SHELL before
    # `modal run`; the entrypoint's step-1b guard fail-fasts (pre-approval) if the captured names do
    # not match these config fields, rather than silently ignoring them.
    huggingface_secret_name: str = Field(
        default="my-huggingface-secret",
        description="Name of the Modal secret carrying the HF token (gated weight downloads).",
    )
    wandb_secret_name: str = Field(
        default="my-wandb-secret",
        description="Name of the Modal secret carrying the wandb API key (run logging).",
    )
    # Issue #33 finding 3: hf_gated_secret_name is the coherence-asymmetry fix for the THIRD secret
    # (fns.py's HF_GATED_SECRET_NAME) — it was env-overridable (SIGNET_HF_GATED_SECRET_NAME) but had
    # NO config field, so unlike its two siblings above it could not be compared against the
    # entrypoint's step-1b pre-approval name guard. Modal resolves EVERY Secret.from_name(...) in the
    # app graph at import time for ANY mode's dispatch (app.py:86) — this secret is NOT "--mode fuse
    # only" as the README previously stated; a wrong/missing name fails every mode, not just fuse.
    hf_gated_secret_name: str = Field(
        default="hf-gated-secret",
        description="Name of the Modal secret carrying an HF_TOKEN for an account that accepted a "
        "GATED adapter's license terms (currently consumed by fuse only, but resolved by Modal for "
        "EVERY mode's dispatch — see app.py's app-graph-wide secret resolution). Matches fns.py's "
        "HF_GATED_SECRET_NAME env-override default so an unconfigured account is unaffected.",
    )

    # ------------------------------------------------------------------------------------------
    # Modal RESOURCE NAMES — the App name + the three Volume names (D-NOHARDCODE / AUDIT #1).
    #
    # ⛔ WHY THE DEFAULTS STILL SAY "signe-*" AFTER THE SIGNET RENAME — DO NOT "FIX" THESE.
    # These four strings are not branding: they are the NAMES OF PRE-EXISTING MODAL RESOURCES that
    # already hold this project's live data (the weights Volume alone carries ~134 GiB; the
    # checkpoints Volume carries every committed training checkpoint). ``Volume.from_name(...,
    # create_if_missing=True)`` does NOT fail on a name it has never seen — it silently provisions a
    # NEW, EMPTY Volume. So renaming a default here does not break loudly; it makes the trainer
    # quietly look at empty storage while the real data sits untouched under the old name. The
    # signe -> Signet rename is a PUBLIC-IDENTITY change (package, CLI, docs, license) and
    # deliberately stops at this boundary.
    #
    # They are fields (not literals) because the audit found these names hardcoded across ~15
    # scripts, which made the trainer unusable against any other Modal account. A beta user points
    # these at THEIR OWN Volumes/App via YAML (or the SIGNET_* env vars app.py reads at import).
    # See README "Pointing the trainer at your own Modal account".
    # ------------------------------------------------------------------------------------------
    app_name: str = Field(
        default="signe-trainer",
        description="Modal App name (``modal.App(...)``); also what ``modal app list/logs`` "
        "attributes a run to. DEFAULT INTENTIONALLY PRE-RENAME: live/in-flight runs are dispatched "
        "under this exact App name — changing it orphans them from the status tooling. Override "
        "per-account. Read by app.py at MODULE-IMPORT time via SIGNET_APP_NAME.",
    )
    weights_volume_name: str = Field(
        default="signe-trainer-weights",
        description="Modal Volume holding base weights (LTX-2.3 + Gemma + H3 components). DEFAULT "
        "INTENTIONALLY PRE-RENAME: this Volume already holds ~134 GiB of downloaded weights, and "
        "create_if_missing=True would silently mount a new EMPTY Volume under a renamed string. "
        "Override per-account. Read by app.py via SIGNET_WEIGHTS_VOLUME_NAME.",
    )
    dataset_volume_name: str = Field(
        default="signe-trainer-dataset",
        description="Modal Volume holding staged clips + the encoded/pre-computed latent corpus. "
        "DEFAULT INTENTIONALLY PRE-RENAME (see weights_volume_name — silent empty-Volume hazard). "
        "Override per-account. Read by app.py via SIGNET_DATASET_VOLUME_NAME.",
    )
    checkpoints_volume_name: str = Field(
        default="signe-trainer-checkpoints",
        description="Modal Volume holding training checkpoints, samples and grids. DEFAULT "
        "INTENTIONALLY PRE-RENAME (see weights_volume_name — silent empty-Volume hazard); it "
        "currently holds every checkpoint of the completed r1 round. Override per-account. Read by "
        "app.py via SIGNET_CHECKPOINTS_VOLUME_NAME.",
    )

    # D-8-YOLOCAP — cumulative session-spend cap + ledger path. Bounds yolo autonomy by REAL
    # cumulative spend (session_cap.py), not just the per-run cost_guardrail_usd above. Both are
    # config-driven (D-NOHARDCODE) so the harness/skill never hardcodes the cap or the ledger path.
    # 10.0 is the RESEARCH A3 proposed house default the operator confirms at setup. Known tension
    # since issue #45 PR-2: the ledger now books the WORST-CASE authorized ceiling
    # (cost.guardrail_check's lives x bounded_hours), so a single train-shaped dispatch alone books
    # ~$54 at the ModalConfig defaults and a fresh $10-cap session asks on its FIRST dispatch. That
    # bounds unattended autonomy exactly as designed, at the cost of yolo runs asking until the cap
    # is raised at setup (the live setup-gate cap observed in practice is $200). Moving this HOUSE
    # default — or booking the single-life estimate while only the guardrail prices the ceiling —
    # is an operator ruling, deliberately left open here.
    session_cap_usd: float = Field(
        default=10.0,
        ge=0.0,
        description="[D-8-YOLOCAP] cumulative session-spend cap (USD) — the HOUSE DEFAULT in the "
        "WR-02 chain. projected + spent must stay <= this or the harness drops to ask-first. The "
        "per-session override is the session_cap_usd the setup gate writes into "
        "session_spend_ledger_path; when present that value is the live cap, else this default. "
        "NOTE (issue #45 PR-2): the ledger now books the worst-case retry ceiling, so a single "
        "default train dispatch ($54.12 ceiling) exceeds this $10 default and drops to ask-first "
        "immediately — that bounds unattended autonomy exactly as D-8-YOLOCAP intends, but makes "
        "yolo runs ask on their first dispatch until the operator raises the cap at setup (the "
        "live setup-gate cap observed in practice is $200). Whether the HOUSE default moves, or "
        "the ledger should book the single-life estimate while only the guardrail prices the "
        "ceiling, is an operator ruling — deliberately not decided here.",
    )
    session_spend_ledger_path: str = Field(
        default=".planning/harness/SESSION-STATE.json",
        description="[D-8-YOLOCAP] path to the SESSION-STATE.json cumulative-spend ledger read by "
        "session_cap.read_ledger / append_spend / consume_blanket. The SINGLE authoritative ledger "
        "path (WR-02): the training-run skill reads it from here, never a hardcoded literal "
        "(D-NOHARDCODE). PROJECT-RELATIVE on purpose: the ledger is LIVE per-project state (one "
        "project's accumulating spend), so unlike the packaged SPEC/TEMPLATE data in "
        "signet_trainer.harness_data it must NOT ship inside the wheel and must not be shared "
        "across projects. A fresh project has no ledger yet — that is a fresh session (spend 0.0), "
        "not an error; seed one by copying the packaged SESSION-STATE.template.json "
        "(signet_trainer.harness_data.spec_path('SESSION-STATE.template.json')) to this path, or "
        "set this field to wherever your project keeps it.",
    )


class MaskCondition(_Base):
    """One ``mask`` validation-sample condition: an input clip + its aligned mask (Phase 9, INPAINT).

    The schema surface for requesting a MASKED test render at sample time (GATE-SPEC-inpaint-a2v
    rev 2: "validation = held-out clip masked + regenerated"). Both paths are carried as DATA —
    Volume-relative, NOT FS-validated locally (Pitfall 1, same convention as ``ConditioningItem``);
    existence is resolved Modal-side where the Volume mounts. The sampler branch that CONSUMES this
    condition (encode input video + per-token denoise mask — an ic_lora-pipeline-class port) is a
    separate build item; the schema is declared first so a masked render is a config-visible,
    fail-fast request rather than a hardcoded path (D-NOHARDCODE).
    """

    type: Literal["mask"] = Field(
        default="mask",
        description="Condition kind discriminator. 'mask' is the Phase-9 masked-render condition; "
        "future condition kinds widen this into a discriminated union on 'type'.",
    )
    video: str = Field(
        ...,
        description="Volume-relative path to the input/held-out test clip to be masked + "
        "regenerated. DATA only — NOT FS-validated locally (Pitfall 1); resolved Modal-side.",
    )
    mask: str = Field(
        ...,
        description="Volume-relative path to the mask aligned 1:1 to the clip (same F/H/W; "
        "precedent polarity: region-to-generate BLACK(0), context WHITE(1)). DATA only — NOT "
        "FS-validated locally (Pitfall 1); resolved Modal-side.",
    )


class AudioCondition(_Base):
    """One ``audio`` validation-sample condition: a driving-audio clip (Phase 9, AUDIO-TO-VIDEO).

    The schema surface for requesting an a2v test render driven by a ``.wav`` (GATE-SPEC-inpaint-a2v
    rev 2 item 7: "encode a .wav via the audio VAE at sample time"). The path is carried as DATA —
    Volume-relative, NOT FS-validated locally (Pitfall 1, same convention as ``MaskCondition``);
    existence is resolved Modal-side where the Volume mounts. The sampler branch that CONSUMES this
    condition (encode the .wav via the audio VAE encoder + frozen-audio conditioning render) is the
    Modal-side a2v render path; the schema is declared first so a driving-audio render is a
    config-visible, fail-fast request rather than a hardcoded path (D-NOHARDCODE).
    """

    type: Literal["audio"] = Field(
        default="audio",
        description="Condition kind discriminator. 'audio' is the Phase-9 a2v driving-audio render "
        "condition; it shares the discriminated-union surface with the inpaint 'mask' kind.",
    )
    audio: str = Field(
        ...,
        description="Volume-relative path to the driving-audio clip (a ``.wav``) for this render. "
        "DATA only — NOT FS-validated locally (Pitfall 1); resolved Modal-side. Only valid when "
        "conditioning.mode == 'audio_to_video'.",
    )


class ValidationSample(_Base):
    """One requested validation render: its prompt + its conditions travel TOGETHER (Phase 9).

    An OBJECT (same D-6-ITEMS rationale as ``ConditioningItem`` — NOT parallel prompt/condition
    lists) so a sample's prompt and its condition can never desync across a config edit.
    A condition-LESS render request belongs in ``validation.prompts`` (the existing surface), so
    ``conditions`` requires at least one entry — an empty list here would silently duplicate the
    prompts path (lean field-split: no ambiguous config block).

    ``conditions`` is a discriminated union on ``type``: ``mask`` (inpaint held-out clip + mask) or
    ``audio`` (a2v driving ``.wav``). The cross-block guard on ``SignetConfig`` fail-fasts a condition
    kind whose ``conditioning.mode`` doesn't match (a 'mask' outside inpaint / an 'audio' outside
    audio_to_video would be silently ignored on a metered render).
    """

    prompt: str = Field(
        ...,
        description="The prompt for this conditioned render (travels WITH its conditions; "
        "plain unconditioned prompts stay in validation.prompts).",
    )
    conditions: list[MaskCondition | AudioCondition] = Field(
        ...,
        min_length=1,
        description="The sample's conditions — a union of 'mask' (inpaint) and 'audio' (a2v) kinds, "
        "disambiguated by their fields under extra='forbid' (a {video, mask} dict is a MaskCondition; "
        "an {audio} dict is an AudioCondition; the optional 'type' discriminator is respected when "
        "present). At least one is required — a condition-less sample belongs in validation.prompts.",
    )


class ValidationConfig(_Base):
    """D-14 — reserve the validation/sampling block from day one (Phase 4.1 extends it)."""

    interval: int = Field(default=250, ge=1)
    prompts: list[str] = Field(default_factory=list)
    frame_count: int = Field(default=49, ge=1)
    guidance_scale: float = Field(default=3.0, ge=0.0)
    negative_prompt: str | None = Field(
        default=None,
        description="Negative prompt for render arms that take one (qwen_image today). None keeps "
        "the family's own default (Qwen-Image ships a single space, which keeps true-CFG on). Set "
        "it to render the way a checkpoint's card says to — Qwen-Image-2512's card drops the "
        "positive 'Ultra HD, 4K' suffix and instead carries a long anti-AI-look negative.",
    )
    num_samples: int = Field(default=1, ge=1)
    seed: int = Field(default=42)

    # Phase-4.1 (INFR-01) LTX canonical sampling fields. Defaults are the RE-VALIDATED
    # LTX-2.3 params (D-PARAMS-1, RESEARCH §Canonical Params @ pinned SHA d6053703) — NOT
    # the Wan-tuned set (no UniPC / shift / frames=33 / guidance=5 / steps=50). There is
    # deliberately NO ``decode_timestep`` field: the ValidationSampler port target has no
    # consumer for it (RESEARCH Pitfall 3). Euler + STG is the clean LTX LoRA path.
    num_inference_steps: int = Field(default=30, ge=1)
    stg_scale: float = Field(default=1.0, ge=0.0)
    stg_blocks: list[int] = Field(default_factory=lambda: [29])
    stg_mode: str = Field(default="stg_v")
    frame_rate: float = Field(default=25.0, gt=0.0)
    width: int = Field(default=768, ge=32)
    height: int = Field(default=352, ge=32)
    # D-DEPTH-1: two-stage spatial upscaler is a separate default-OFF plan/wave; keep it
    # gated here so the single-stage grid never depends on the upscaler weights.
    two_stage_upscale: bool = Field(
        default=False, description="D-DEPTH-1: two-stage spatial upscaler, default OFF"
    )
    # Phase 10 (H3) — waive MiniMax-H3's 5-15 s GENERATION band for this render.
    #
    # WHY A WAIVER EXISTS. A campaign that trains STILLS stages each one as the shortest legal
    # `17n + 5` clip, so its trained length sits BELOW the band by construction and every
    # evaluation it will ever run is off-band. Rendering ~18x longer than trained is not a
    # neutral substitute for rendering at the trained length — it is a different question about
    # the same weights, and telling those two apart is the whole point.
    #
    # WHAT IT WAIVES, AND WHAT IT CANNOT. The band is a POLICY: the pipeline reads it off two
    # `@property` on `MiniMaxH3ModularPipeline`, and the render widens them for itself. It does
    # NOT waive the video VAE's 22-frame DECODE FLOOR (`H3_DECODE_FLOOR_FRAMES`), which is
    # arithmetic — below it the decoder's chunk list is empty and `torch.cat([])` raises AFTER
    # the whole denoise has been paid for. Nor does it waive the `17n + 5` law.
    #
    # Config-first per D-NOHARDCODE, default False so every existing config renders
    # byte-identically and still gets the pre-flight refusal.
    allow_offband_frame_count: bool = Field(
        default=False,
        description="H3: allow validation.frame_count outside MiniMax-H3's 5-15 s generation "
        "band, to evaluate a model AT ITS TRAINED LENGTH when that length is off-band. Widens "
        "the pipeline's min/max duration for this render only. Does NOT waive the 22-frame VAE "
        "decode floor or the 17n+5 law. Default False = historical behaviour.",
    )
    # Phase 10 (H3 / ref2v) — WHICH manifest row supplies the reference slots this render conditions
    # on. Named by the config's own declared subject-id vocabulary
    # (``h3.character_reference_sizes`` / ``h3.environment_reference_sizes``, third tuple element),
    # in D-10-REFORDER order, NOT by a row index and NOT by a clip name:
    #
    #   * an INDEX silently re-points if the manifest is ever re-staged in a different order, and it
    #     names the row rather than the thing the eval actually varies;
    #   * a clip/media name is client property and must never enter a tracked file;
    #   * a subject-id list names the reference CONDITION itself, which is what the render is a probe
    #     of. Re-staging cannot change what ``["C", "018"]`` means.
    #
    # The order is matched EXACTLY against the resolved slots, so this never re-orders anything: it
    # only chooses which row supplies them, and a list written in the wrong order is refused rather
    # than quietly accepted (D-10-REFORDER puts the environment reference LAST).
    #
    # Default [] keeps every existing config byte-identically unaffected — manifest row 0, exactly as
    # before.
    reference_subject_ids: list[str] = Field(
        default_factory=list,
        description="H3 ref2v: the reference slots this render conditions on, as subject_ids in "
        "D-10-REFORDER order (e.g. ['C', '018']). The first manifest row whose seeded rotation "
        "resolves to exactly these slots is used. Empty (default) = manifest row 0, the historical "
        "behaviour. Stable across a re-stage; never an index, never a clip name.",
    )
    # D-9-OFFL02-CLOSE — the OFFL-02 in-loop-sampling / decoder knob. Config-first (D-NOHARDCODE).
    in_loop_sampling: bool = Field(
        default=False,
        description="[D-9-OFFL02-CLOSE] When True the TRAIN path loads with_video_vae_decoder=True "
        "and renders an in-loop validation sample every checkpoint_every steps under active "
        "block-swap (OFFL-02 live proof). Requires validation.prompts to be non-empty. Default False "
        "keeps the training load decoder-off (current behavior). Config-first per D-NOHARDCODE.",
    )
    # Phase 9 (INPAINT) — conditioned validation renders. Each entry is a prompt + its condition
    # objects (today: the 'mask' kind — a held-out clip masked + regenerated, GATE-SPEC rev 2).
    # Default [] keeps every existing config loading unchanged (backward-compat, same convention
    # as prompts). The mask kind is only meaningful when conditioning.mode == 'inpaint' — the
    # cross-block guard lives on SignetConfig (mode is on conditioning, samples on validation).
    samples: list[ValidationSample] = Field(
        default_factory=list,
        description="Conditioned validation renders: {prompt, conditions[]} objects (Phase 9 — "
        "'mask' is the only condition kind today). Plain unconditioned prompts stay in prompts. "
        "Mask conditions require conditioning.mode == 'inpaint' (cross-checked at SignetConfig).",
    )

    @model_validator(mode="after")
    def _check_samples(self) -> "ValidationConfig":
        # T-06-02 / WR-09 shape: every operator-authored sample-condition path obeys the documented
        # Volume-relative contract AT CONFIG LOAD (joined under the Volume prefix Modal-side —
        # pathlib join semantics let an absolute value REPLACE the prefix and '..' escape it).
        # NOTE: deliberately on the ValidationConfig model_validator, NOT a MaskCondition
        # field_validator — same rationale as ConditioningItem.image: the Modal sample branch may
        # rebuild per-render condition views with container-ABSOLUTE resolved paths after load,
        # which must stay legal.
        for i, sample in enumerate(self.samples):
            for j, cond in enumerate(sample.conditions):
                if cond.type == "mask":
                    validate_volume_relative_path(
                        cond.video, field=f"samples[{i}].conditions[{j}].video"
                    )
                    validate_volume_relative_path(
                        cond.mask, field=f"samples[{i}].conditions[{j}].mask"
                    )
                elif cond.type == "audio":
                    validate_volume_relative_path(
                        cond.audio, field=f"samples[{i}].conditions[{j}].audio"
                    )
        return self

    @model_validator(mode="after")
    def _check_in_loop_sampling(self) -> "ValidationConfig":
        # Fail-fast PRE-approval (WR-04): an in-loop sample with no prompt is a misconfiguration, not
        # a silent no-op — the decoder would load (VRAM cost) with nothing to render. Reject at config
        # load, before any metered dispatch.
        if self.in_loop_sampling and not self.prompts:
            raise ValueError(
                "in_loop_sampling is True but validation.prompts is empty: the OFFL-02 in-loop "
                "sample renders one of validation.prompts every checkpoint_every steps — with no "
                "prompt the decoder would load (VRAM cost) with nothing to render. Add at least one "
                "prompt or set in_loop_sampling: false (fail-fast pre-approval, D-9-OFFL02-CLOSE)."
            )
        return self

    @model_validator(mode="after")
    def _check_prompt_slug_collision(self) -> "ValidationConfig":
        # #22 finding 5 (cheap slice): inference/grid.py's `slug()` is the SOLE per-row clip
        # filename key for validation.prompts renders, and it truncates every prompt to its first
        # 60 alnum-ish characters (_SLUG_MAX_LEN). Two prompts sharing that prefix collide on the
        # same filename. Before resume (D-8) this was a silent overwrite; under resume it is a
        # silently SKIPPED render — `_render` finds the file already non-empty from the FIRST
        # prompt and never renders the second, so the colliding row shows the first prompt's
        # pixels and zero GPU work ever reveals it. The house eval convention (a couple of
        # in-distribution prompts plus ranging probes built on the same anchor words) actively
        # produces near-duplicate 60-char prefixes, so this is refused for free at config load
        # rather than discovered inside a metered container.
        from signet_trainer.inference.grid import slug  # noqa: PLC0415 — stdlib-only at module scope

        by_slug: dict[str, list[str]] = {}
        for p in self.prompts:
            by_slug.setdefault(slug(p), []).append(p)
        collisions = {k: v for k, v in by_slug.items() if len(v) > 1}
        if collisions:
            raise ValueError(
                f"validation.prompts has {len(collisions)} slug collision(s) — prompts that "
                f"reduce to the SAME inference/grid.py `slug()` (first ~60 alnum-ish characters): "
                f"{collisions}. Under resume the colliding row's render is silently SKIPPED (the "
                "second prompt never gets its own file — `_render` sees the first prompt's file "
                "already non-empty and moves on), showing one prompt's pixels under the other's "
                "banner with no GPU work to reveal it (#22 finding 5). Reword one of each "
                "colliding pair so their first ~60 characters differ."
            )
        return self


class ConditioningItem(_Base):
    """One multi-frame keyframe: which pixel frame to anchor, its image, and its strength (D-6-ITEMS).

    An OBJECT (per D-6-ITEMS — NOT parallel image/index/strength lists) so a keyframe's three
    attributes travel together and can never desync across a config edit. ``image`` is carried as
    DATA — NOT FS-validated locally (Pitfall 1, same convention as ``reference_images``); existence
    is resolved Modal-side where the Volume mounts. ``frame_index`` alignment/range is validated by
    ``validate_conditioning_items`` at ``SignetConfig`` construction (it needs ``training_dims``).
    """

    image: str = Field(
        ...,
        description="Volume-relative reference-image path for this keyframe. DATA only — NOT "
        "FS-validated locally (Pitfall 1); resolved Modal-side.",
    )
    frame_index: int = Field(
        ...,
        description="Which pixel frame this keyframe anchors. Must be % TIME_SCALE (8) == 0 and in "
        "[0, F-1]; validated cross-field at SignetConfig load (needs training_dims).",
    )
    strength: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Conditioning strength for this keyframe; denoise_mask = 1 - strength.",
    )


class ConditioningConfig(_Base):
    """Reference-control block. Phase 5 adds single-frame, Phase 6 adds multi-frame; ``mode`` is an
    allowlist (D-NOHARDCODE).

    The conditioning probability + strength are TUNABLE config, never hardcoded (SC#1 / D-CONDP /
    D-STRENGTH). ``mode`` is fail-fast validated against the allowlist {none, single_frame,
    multi_frame}; Phase 7 widens it further. CONTRADICTION #2 (must-honor): the strength field is
    ``first_frame_conditioning_strength`` — the phantom noise-scale knob named in CONTEXT
    D-STRENGTH is deliberately absent (it does not exist on the ltx-trainer / ltx-core path
    signet uses).

    Phase 6 (REF-02) adds the multi-frame surface: an object-list ``conditioning_items`` plus the
    ``max_conditioning_items`` / ``conditioning_strength_range`` / ``conditioning_source`` knobs. A
    ``model_validator`` enforces the strength-range invariant and a BIDIRECTIONAL lean field-split
    so neither the Phase-5 nor the Phase-6 conditioning block is ever silently ignored.
    """

    mode: str = Field(default="none", description="Reference-control mode; Phases 5-7 add the rest.")
    first_frame_conditioning_p: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="P(condition on first frame) during training. Canonical LTX default is 0.1; "
        "signet ships 1.0 (always-condition) for the strongest single-frame anchoring (D-CONDP).",
    )
    first_frame_conditioning_strength: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Conditioning strength; denoise_mask = 1 - strength (ltx_core ConditioningItem "
        "semantics). 1.0 = hard-clean/anchored = the ValidationSampler condition_image path. NOT "
        "yet consumed by ANY training path: the single_frame path is ALWAYS hard-clean "
        "(SingleFrameStrategy stores but never uses it) and multi_frame strengths flow from "
        "conditioning_items / conditioning_strength_range instead — so non-default values are "
        "REJECTED in both modes by the model_validator until a phase actually wires it (lean "
        "field-split, WR-03). NOTE: this is the canonical strength knob, NOT the phantom "
        "noise-scale field named in CONTEXT D-STRENGTH (CONTRADICTION #2).",
    )
    reference_images: list[str] = Field(
        default_factory=list,
        description="Volume-relative reference-image paths, paired positionally with "
        "validation.prompts to build the single-frame sample grid (D-REFIMG / D-GRID). "
        "Carried as DATA — NOT FS-validated locally (Pitfall 1); resolved Modal-side.",
    )
    original_videos: list[str] = Field(
        default_factory=list,
        description="Volume-relative ORIGINAL (photoreal) clip paths for the IC-LoRA re-skin grid "
        "col-1 (07-15 GAP-2 / D-NOHARDCODE), paired positionally with validation.prompts — same "
        "shape as reference_images but the SOURCE footage, not the seg-map. Carried as DATA — NOT "
        "FS-validated locally (Pitfall 1); resolved Modal-side under CHECKPOINTS_DIR. An ic_lora "
        "col-1 feature: rejected non-empty under mode != 'ic_lora' (lean field-split). Default []: "
        "absent -> col-1 falls back cleanly to 'original not staged'.",
    )

    # ---- Phase 6 (REF-02) multi-frame fields ----
    conditioning_items: list[ConditioningItem] = Field(
        default_factory=list,
        description="Multi-frame keyframes as OBJECTS {image, frame_index, strength} (D-6-ITEMS — "
        "NOT parallel lists). Only meaningful when mode == 'multi_frame'; frame_index alignment/range "
        "is validated cross-field at SignetConfig load.",
    )
    max_conditioning_items: int = Field(
        default=1,
        ge=1,
        le=8,
        description="Upper bound on conditioning_items per sample (D-6-MAXITEMS). 3 = real keyframe "
        "training; bounded [1,8] so a runaway value can never reach a metered container.",
    )
    conditioning_strength_range: tuple[float, float] = Field(
        default=(0.3, 1.0),
        description="(lo, hi) strength-sampling range for multi-frame conditioning (D-6-STRENGTH-DIST). "
        "Default (0.3, 1.0); validated 0 <= lo <= hi <= 1 by the model_validator.",
    )
    conditioning_source: Literal["self", "paired"] = Field(
        default="self",
        description="Where conditioning latents come from (D-6-CONDSOURCE). Phase 6 accepted "
        "Literal['self'] ONLY; Phase 7 (REF-03) re-widens to Literal['self', 'paired'] now that the "
        "paired reference_latents/ pre-encode pipeline ships. 'paired' is only meaningful in "
        "mode == 'ic_lora' (the lean field-split rejects it in every other mode).",
    )

    # ---- Phase 7 (REF-03) IC-LoRA in-context video-to-video fields (D-NOHARDCODE) ----
    # Every IC-LoRA tunable is a documented, fail-fast config field BEFORE any GPU is touched. All
    # are only meaningful when mode == 'ic_lora'; the bidirectional lean field-split in the
    # model_validator rejects a non-default value under any other mode (never silently ignored).
    reference_latents_dir: str = Field(
        default="reference_latents",
        description="Sub-dir under preprocessed_data_root holding the paired REFERENCE latents "
        "(mirrors the upstream ltx-trainer video_to_video default). Existence is checked Modal-side "
        "where the Volume mounts, NOT locally (Pitfall 1). Only valid in mode == 'ic_lora'.",
    )
    reference_downscale_factor: int = Field(
        default=1,
        ge=1,
        description="Reference clip is encoded at 1/n the target resolution for token efficiency "
        "(canonical _infer_reference_downscale_factor is an INT; D-7-REF11 keeps 1:1 = 1 for the "
        "first proof — CONTEXT's '1.0' reconciled to int=1, RESEARCH A1). Only valid in "
        "mode == 'ic_lora'.",
    )
    reference_column: str = Field(
        default="reference_path",
        description="metadata.jsonl column naming each sample's reference clip, consumed by the "
        "paired preprocess (07-06/07-11). Only valid in mode == 'ic_lora'.",
    )
    seg_palette_name: str = Field(
        default="compact_driving_v1",
        description="D-7-PALETTE config-visible handle: names WHICH palette table in "
        "data/seg_palette.py (the PALETTES registry) the seg-map remap uses, so the palette is "
        "config-selected rather than an anonymous hardcode (D-NOHARDCODE). The seg staging/extraction "
        "reads this name (07-06/07-11). Only valid in mode == 'ic_lora'.",
    )
    frozen_adapter_path: str | None = Field(
        default=None,
        description="D-7-FREEZE: Volume-relative path to an existing LoRA adapter loaded FROZEN "
        "(official IC-LoRA or a community weight) that a new adapter trains on top of. Routed through "
        "validate_volume_relative_path (T-07-02). None = no frozen stacking. Only valid in "
        "mode == 'ic_lora'.",
    )
    frozen_adapter_format: Literal["peft", "comfy"] = Field(
        default="peft",
        description="D-7-FREEZE: format of frozen_adapter_path. 'peft' = a signet-produced adapter "
        "(no conversion); 'comfy' = a single-file comfy adapter needing comfy->PEFT key conversion. "
        "Only valid in mode == 'ic_lora'.",
    )

    # ---- Phase 9 (INPAINT) masked-region inpaint fields (GATE-SPEC-inpaint-a2v rev 2, D-NOHARDCODE) ----
    # Prior-project flexible/mask semantics on the ENCODED tensor: mask>0.5 tokens = clean latent +
    # timestep 0 + excluded from loss (KEEP); mask<=0.5 = noised + in loss (GENERATE). Both knobs are
    # documented, fail-fast config fields BEFORE any GPU is touched; only meaningful when
    # mode == 'inpaint' (the bidirectional lean field-split below — same shape as the ic_lora block).
    inpaint_mask_dir: str = Field(
        default="video_masks",
        description="Sub-dir under preprocessed_data_root holding the per-sample encoded mask "
        "tensors (one .pt per sample, same rel path as latents/; float32 [F_lat, H_lat, W_lat], "
        "values {0.,1.} thresholded at 0.5 at encode time). [precedent] prior-project flexible/mask "
        "dataset layout. Existence is checked Modal-side where the Volume mounts, NOT locally "
        "(Pitfall 1). Only valid in mode == 'inpaint'.",
    )
    inpaint_mask_probability: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="P(apply the spatial mask conditioning to a sample during training). "
        "[precedent] the prior project's always-masked inpaint config: mask prob 1.0 is the "
        "validated recipe. Only valid in mode == 'inpaint'.",
    )

    @field_validator("mode")
    @classmethod
    def _check_mode(cls, v: str) -> str:
        # Fail-fast allowlist at model_validate time, before any GPU (D-NOHARDCODE / CONF-02).
        return validate_conditioning_mode(v)

    @model_validator(mode="after")
    def _check_multi_frame_fields(self) -> "ConditioningConfig":
        # 1) strength-range invariant: 0 <= lo <= hi <= 1 (fail-fast, names the offending range).
        lo, hi = self.conditioning_strength_range
        if not (0.0 <= lo <= hi <= 1.0):
            raise ValueError(
                f"invalid conditioning_strength_range {(lo, hi)!r}: require 0.0 <= lo <= hi <= 1.0 "
                f"(got lo={lo}, hi={hi})."
            )
        # 2) lean field-split (forward): conditioning_items only make sense in multi_frame mode.
        if self.conditioning_items and self.mode != "multi_frame":
            raise ValueError(
                f"conditioning_items is set but mode is {self.mode!r}: the object-list is only valid "
                f"when mode == 'multi_frame' (lean field-split — no silently-ignored config block)."
            )
        # 3) lean field-split (reverse): non-default Phase-5 fields must not linger in multi_frame
            #   mode, or a stale single-frame block would be silently ignored (RESEARCH Seam A pt 7).
        if self.mode == "multi_frame":
            if self.first_frame_conditioning_p != 1.0:
                raise ValueError(
                    "first_frame_conditioning_p is non-default while mode == 'multi_frame': the "
                    "Phase-5 single-frame field would be silently ignored; remove it (lean field-split)."
                )
            if self.first_frame_conditioning_strength != 1.0:
                raise ValueError(
                    "first_frame_conditioning_strength is non-default while mode == 'multi_frame': the "
                    "Phase-5 single-frame field would be silently ignored; remove it (lean field-split)."
                )
            if self.reference_images:
                raise ValueError(
                    "reference_images is non-empty while mode == 'multi_frame': the Phase-5 "
                    "single-frame field would be silently ignored; use conditioning_items instead "
                    "(lean field-split)."
                )
        # 4) lean field-split (WR-03): first_frame_conditioning_strength is consumed by NO
        #    single_frame path either — SingleFrameStrategy is hard-clean (strength ≡ 1.0; it
        #    stores the value without using it) and loop.py threads only the p knob. A config with
        #    mode: single_frame, strength: 0.5 would load clean and silently train at 1.0 — the
        #    exact silently-ignored-knob class this validator exists to prevent. Reject non-default
        #    values until a phase actually wires strength into the single_frame training path.
        if self.mode == "single_frame" and self.first_frame_conditioning_strength != 1.0:
            raise ValueError(
                "first_frame_conditioning_strength is non-default while mode == 'single_frame': "
                "the single-frame path is ALWAYS hard-clean (strength = 1.0; SingleFrameStrategy "
                "does not consume this knob yet), so the value would be silently ignored (lean "
                "field-split). Remove it (or keep the 1.0 default) until a phase wires strength "
                "into the single_frame training path."
            )
        # 5) T-06-02 / WR-09: enforce the documented "Volume-relative" contract on every
        #    operator-authored reference path AT CONFIG LOAD — pathlib join semantics make
        #    ``CHECKPOINTS_DIR / value`` REPLACE the prefix for an absolute value and let ``..``
        #    escape it. NOTE: this deliberately lives on the ConditioningConfig model_validator,
        #    NOT as a ConditioningItem.image field_validator — the Modal sample branch rebuilds
        #    per-column ConditioningItem views with container-ABSOLUTE resolved paths after load
        #    (fns.py: ``image=str(CHECKPOINTS_DIR / item.image)``), which must stay legal.
        for i, item in enumerate(self.conditioning_items):
            validate_volume_relative_path(item.image, field=f"conditioning_items[{i}].image")
        for i, ref in enumerate(self.reference_images):
            validate_volume_relative_path(ref, field=f"reference_images[{i}]")
        # 07-15 GAP-2: the col-1 ORIGINAL clips obey the SAME Volume-relative contract as the
        # reference seg-maps (REUSE the existing validator; no validators.py edit).
        for i, ov in enumerate(self.original_videos):
            validate_volume_relative_path(ov, field=f"original_videos[{i}]")
        # 6) Phase 7 (REF-03) IC-LoRA lean field-split — SAME bidirectional shape as the Phase-6
        #    multi_frame guards. FORWARD: the reference_* / seg_palette_name / frozen_adapter_*
        #    fields (and conditioning_source == 'paired') carry the in-context video-to-video surface,
        #    meaningful ONLY when mode == 'ic_lora'. REVERSE: a non-default value on any of them while
        #    mode != 'ic_lora' would be silently ignored, so it dies at config load (fail-fast).
        ic_lora_field_defaults = {
            "reference_latents_dir": "reference_latents",
            "reference_downscale_factor": 1,
            "reference_column": "reference_path",
            "seg_palette_name": "compact_driving_v1",
            "frozen_adapter_path": None,
            "frozen_adapter_format": "peft",
        }
        if self.mode != "ic_lora":
            nondefault = [
                name
                for name, default in ic_lora_field_defaults.items()
                if getattr(self, name) != default
            ]
            if self.conditioning_source == "paired":
                nondefault.append("conditioning_source='paired'")
            if nondefault:
                raise ValueError(
                    f"IC-LoRA field(s) {nondefault} set while mode is {self.mode!r}: the "
                    f"reference_*, seg_palette_name, frozen_adapter_*, and conditioning_source='paired' "
                    f"fields are only valid when mode == 'ic_lora' (lean field-split — no "
                    f"silently-ignored config block). Remove them or set mode: ic_lora."
                )
        # 6a-2) 07-15 GAP-2 REVERSE guard: original_videos is an ic_lora col-1 (re-skin grid) feature.
        #       A non-empty list under any other mode would be silently dropped on a metered render
        #       (same "no silently-ignored config block" shape as the reference_images-under-multi_frame
        #       reverse guard). Fail-fast at config load.
        if self.original_videos and self.mode != "ic_lora":
            raise ValueError(
                f"original_videos is non-empty while mode is {self.mode!r}: the col-1 ORIGINAL-clip "
                "list is an ic_lora re-skin-grid feature (07-15 GAP-2) and would be silently ignored "
                "in any other mode (lean field-split). Remove it or set mode: ic_lora."
            )
        # 6b) WR-01 (FORWARD, unwired-knob guard): reference_latents_dir is DOCUMENTED as the paired-
        #     reference sub-dir name, but NOTHING reads it — the 3-source dataset dir name is hardcoded
        #     as the literal "reference_latents" in ICLoraStrategy.get_data_sources() +
        #     _PRECOMPUTED_SOURCE_OUTPUT_KEYS (modal/fns.py). A config with reference_latents_dir:
        #     my_refs would validate clean, then either raise a confusing FileNotFoundError naming
        #     reference_latents/ (if only my_refs/ exists) or silently train on a stale reference_latents/
        #     dir if both exist — the exact silently-ignored-knob class this validator kills. Reject a
        #     non-default value in ic_lora mode until the field is actually threaded (mirrors rule 4).
        if self.mode == "ic_lora" and self.reference_latents_dir != "reference_latents":
            raise ValueError(
                f"reference_latents_dir is non-default ({self.reference_latents_dir!r}) while mode == "
                "'ic_lora', but NO code reads it yet — the 3-source dataset dir name is hardcoded as "
                "'reference_latents' (ICLoraStrategy.get_data_sources() + _PRECOMPUTED_SOURCE_OUTPUT_KEYS). "
                "The value would be silently ignored (WR-01). Keep the 'reference_latents' default until "
                "a phase threads the configured dir name through get_data_sources()."
            )
        # 6c) WR-02 (REVERSE, unwired-knob guard): first_frame_conditioning_p /
        #     first_frame_conditioning_strength are consumed by NO ic_lora path. loop.py threads only
        #     reference_downscale_factor for ic_lora (CR-01) and ICLoraStrategy keeps its own 0.0 p
        #     default; strength is consumed nowhere. A config with mode: ic_lora,
        #     first_frame_conditioning_p: 0.5 would load clean and silently train at 0.0 — the same
        #     silently-ignored-knob class rule 4 kills for single_frame. Reject non-default values in
        #     ic_lora mode until a phase wires them into the ic_lora training path (mirrors rule 4).
        if self.mode == "ic_lora":
            if self.first_frame_conditioning_p != 1.0:
                raise ValueError(
                    "first_frame_conditioning_p is non-default while mode == 'ic_lora': the ic_lora "
                    "path trains at p=0.0 (the reference prefix supplies the conditioning; loop.py "
                    "threads only reference_downscale_factor, and ICLoraStrategy keeps its 0.0 "
                    "default), so the value would be silently ignored (WR-02). Remove it (or keep the "
                    "1.0 default) until a phase wires first_frame_conditioning_p into ic_lora training."
                )
            if self.first_frame_conditioning_strength != 1.0:
                raise ValueError(
                    "first_frame_conditioning_strength is non-default while mode == 'ic_lora': it is "
                    "consumed by NO ic_lora training path, so the value would be silently ignored "
                    "(WR-02). Remove it (or keep the 1.0 default) until a phase wires strength in."
                )
        # 6d) Phase 9 (INPAINT) lean field-split — SAME bidirectional shape as the ic_lora rule 6.
        #     FORWARD: inpaint_mask_dir / inpaint_mask_probability carry the masked-region inpaint
        #     surface (prior-project flexible/mask semantics), meaningful ONLY when mode == 'inpaint'.
        #     REVERSE: a non-default value on either while mode != 'inpaint' would be silently
        #     ignored, so it dies at config load (fail-fast, no silently-ignored config block).
        inpaint_field_defaults = {
            "inpaint_mask_dir": "video_masks",
            "inpaint_mask_probability": 1.0,
        }
        if self.mode != "inpaint":
            nondefault = [
                name
                for name, default in inpaint_field_defaults.items()
                if getattr(self, name) != default
            ]
            if nondefault:
                raise ValueError(
                    f"inpaint field(s) {nondefault} set while mode is {self.mode!r}: the "
                    f"inpaint_mask_dir / inpaint_mask_probability fields are only valid when "
                    f"mode == 'inpaint' (lean field-split — no silently-ignored config block). "
                    f"Remove them or set mode: inpaint."
                )
        # 6e) Inpaint REVERSE guard for the single-frame knobs (mirrors rule 6c for ic_lora): the
        #     inpaint path derives its per-token conditioning from the spatial mask (mask>0.5 =
        #     clean + timestep 0), NOT from first-frame conditioning — first_frame_conditioning_p /
        #     _strength and reference_images are consumed by NO inpaint path, so non-default values
        #     would be silently ignored. Reject them at config load (lean field-split).
        if self.mode == "inpaint":
            if self.first_frame_conditioning_p != 1.0:
                raise ValueError(
                    "first_frame_conditioning_p is non-default while mode == 'inpaint': the inpaint "
                    "path derives conditioning from the spatial mask (mask>0.5 = clean + timestep 0), "
                    "not from first-frame conditioning, so the value would be silently ignored (lean "
                    "field-split). Remove it (or keep the 1.0 default)."
                )
            if self.first_frame_conditioning_strength != 1.0:
                raise ValueError(
                    "first_frame_conditioning_strength is non-default while mode == 'inpaint': it is "
                    "consumed by NO inpaint path (the mask is binary keep/generate), so the value "
                    "would be silently ignored (lean field-split). Remove it (or keep the 1.0 default)."
                )
            if self.reference_images:
                raise ValueError(
                    "reference_images is non-empty while mode == 'inpaint': the single-frame "
                    "reference-image list is consumed by NO inpaint path — masked test renders are "
                    "requested via validation.samples[].conditions (type: mask) instead (lean "
                    "field-split). Remove it."
                )
        # 7) T-07-02 / WR-09: the frozen-adapter path obeys the documented Volume-relative contract
        #    (no absolute path, no '..' escape) — it is joined under the checkpoints Volume prefix
        #    Modal-side, same as the reference-image paths.
        if self.frozen_adapter_path is not None:
            validate_volume_relative_path(self.frozen_adapter_path, field="frozen_adapter_path")
        return self


class DryRunConfig(_Base):
    """signet dry-run block — knobs for the CPU hard gate (CONF-03)."""

    n_text_tokens: int = Field(default=8, ge=1)
    ctx_dim: int = Field(default=16, ge=1)
    cond_first_frame: bool = Field(
        default=True,
        description="Exercise the first-frame conditioning region in the synthetic batch.",
    )


class FuseConfig(_Base):
    """In-Outpainting fuse block (``--mode fuse``) — the CPU-only scaffold build (WR-04).

    The fuse writes to ONE global slot on the shared weights Volume (``DEFAULT_FUSED_FILENAME``),
    and every inpaint run trains against whatever lives there — so replacing it is a deliberate,
    opted-into act, never a side effect of re-dispatching the fuse mode (house rule 6: never
    auto-delete artifacts). Defaults keep every existing YAML loading byte-identically.
    """

    allow_overwrite: bool = Field(
        default=False,
        description="[house rule 6] False (default) = a fuse dispatch REFUSES to replace an existing "
        "fused base at the canonical Volume path and raises naming the file (prior runs trained "
        "against those exact bytes). True = explicit opt-in to re-fuse over it — the staged "
        "tmp-then-os.replace write still guarantees the old artifact survives any FAILED re-fuse.",
    )


# --------------------------------------------------------------------------------------------------
# BK-01 — checkpoint auto-backup config (Phase 09.1, D-BK-1/2/5). Config-first, DEFAULT-OFF so every
# existing YAML loads byte-identically. This is the interface-first CONTRACT the Modal sync/restore
# consumers (09.1-08) read; NO backup activity happens unless enabled=True.
#
# BK-01 re-opens a deliberately-dropped path — enochiatron's HF-upload was cut from signet for
# privacy+cost (checkpoint.py docstring, T-03-44). Re-justified: a PRIVATE HF repo resolves privacy,
# a USER-determined destination resolves both, and off-Volume durability is the new value (a Volume
# is not a backup).
# --------------------------------------------------------------------------------------------------


class BackupConfig(_Base):
    """Checkpoint auto-backup contract (BK-01) — DEFAULT-OFF, mirror-all, private-HF.

    Every field is a documented, defaulted Pydantic ``Field`` (D-NOHARDCODE). ``enabled=False`` is
    the off-default that keeps existing behavior byte-identical (the checkpoint_expected_minutes /
    render_stall precedent). The house scope is ``what='all'`` — mirror EVERY completeness-checked
    checkpoint (D-BK-2): intermediates ARE the research artifacts (the reference campaign's picked likeness was
    step-3000 of a 5000-step run, not the final). ``final`` is a config narrowing for other users,
    NEVER the house default. Destination defaults to a PRIVATE HF repo (D-BK-5) — the durable
    off-Volume default.

    Scope note on destinations: ``hf`` is the only destination WIRED (and durable) this phase.
    ``local`` and ``cloud`` are both schema-ready (enum + seam kept for forward-compat) but NOT
    durable here — an ENABLED ``local`` OR ``cloud`` block FAILS FAST at config load (never deep in
    a Modal function). ``local`` fails because ``backup_sync`` runs in a Modal container with an
    EPHEMERAL filesystem (issue #23 finding 1): a "local" copy is never committed to a Volume and is
    destroyed when the container exits, so it would report success and then vanish. The enum value
    is kept for a future local-runner backup path OUTSIDE Modal (a long-lived process where "local"
    really is durable).
    """

    enabled: bool = Field(
        default=False,
        description="[BK-01] Master gate. False = backup OFF, no behavior change (the None/off-default "
        "precedent; every existing YAML loads byte-identically). ALL backup activity is gated on this.",
    )
    destination: Literal["hf", "local", "cloud"] = Field(
        default="hf",
        description="[D-BK-5] Where completeness-checked checkpoints are mirrored. Default 'hf' = a "
        "PRIVATE HF repo (the durable off-Volume default) — the only destination WIRED this phase. "
        "'local' and 'cloud' are both RESERVED forward-compat values (enum kept) that FAIL FAST at "
        "config load when enabled=True — never discovered deep in a Modal function. 'local' fails "
        "because a Modal container's filesystem is not durable (issue #23 finding 1: no Volume ever "
        "commits it); 'cloud' fails as 'not yet implemented'. HF auth reuses the EXISTING "
        "modal.huggingface_secret_name (no second HF secret field here).",
    )
    repo_id: str | None = Field(
        default=None,
        description="[D-BK-5] Private HF repo id (owner/name) for destination='hf' (required when "
        "enabled + destination='hf'). None for other destinations. Auth via modal.huggingface_secret_name.",
    )
    path: str | None = Field(
        default=None,
        description="Reserved for a future local-runner backup path OUTSIDE Modal (destination='local' "
        "always fails fast at config load when enabled=True — a Modal container's filesystem is not "
        "durable, so this field is not currently consumed by any Modal function). None for other "
        "destinations.",
    )
    cloud_secret_name: str | None = Field(
        default=None,
        description="RESERVED forward-compat creds handle for the future destination='cloud' — a Modal "
        "secret NAME carried as DATA (mirroring modal.huggingface_secret_name), NEVER a literal bucket "
        "URL or credential value. cloud is NOT implemented this phase; an enabled cloud block fails fast.",
    )
    private: bool = Field(
        default=True,
        description="[D-BK-5] A backup HF repo defaults PRIVATE — privacy is what re-justified the "
        "deliberately-dropped HF-upload path (T-03-44). Only meaningful for destination='hf'.",
    )
    what: Literal["all", "final", "final+intervals"] = Field(
        default="all",
        description="[D-BK-2 HOUSE DEFAULT] Backup scope. 'all' = mirror EVERY completeness-checked "
        "checkpoint (the house default; intermediates ARE the research artifacts). 'final' is a "
        "narrowing for OTHER users and is NEVER the house default. 'final+intervals' = final + every "
        "'interval'-step boundary (requires 'interval').",
    )
    interval: int | None = Field(
        default=None,
        gt=0,
        description="Step boundary consumed ONLY when what='final+intervals' (back up every-N boundary "
        "+ final); must be None otherwise (a value the mode never consumes is rejected at load).",
    )

    @model_validator(mode="after")
    def _check_backup_fields(self) -> "BackupConfig":
        # Off block with defaults (incl. a disabled local or cloud block) loads clean — the whole
        # block is inert until enabled=True. Only fire the destination/field checks when enabled.
        if self.enabled:
            if self.destination == "hf":
                # hf consumes repo_id; a stray path / cloud_secret_name would be silently ignored.
                if self.repo_id is None:
                    raise ValueError(
                        "backup.destination='hf' requires backup.repo_id (the private HF repo id) "
                        "when enabled=True — a backup with no target repo would silently no-op durability."
                    )
                if self.path is not None:
                    raise ValueError(
                        "backup.path is set while destination='hf': path is only consumed by "
                        "destination='local' and would be silently ignored (symmetric stray-field "
                        "rejection). Remove it or switch destination."
                    )
                if self.cloud_secret_name is not None:
                    raise ValueError(
                        "backup.cloud_secret_name is set while destination='hf': it is a reserved "
                        "forward-compat field for destination='cloud' and would be silently ignored "
                        "(symmetric stray-field rejection). Remove it."
                    )
            elif self.destination == "local":
                # local is schema-ready but NOT durable on Modal (issue #23 finding 1): backup_sync
                # runs in a Modal container with an EPHEMERAL filesystem, so a "local" copy is never
                # committed to a Volume and is destroyed when the container exits — the copy would
                # report success and then vanish. FIRST reject any stray hf/cloud field (the
                # symmetric stray-field message, mirroring the cloud branch below), THEN fail fast
                # even for an otherwise-clean local block, so a non-durable destination can never
                # reach the CPU Modal function. The enum value is KEPT for a future local-runner
                # backup path OUTSIDE Modal — a long-lived process where "local" really is durable.
                if self.repo_id is not None:
                    raise ValueError(
                        "backup.repo_id is set while destination='local': repo_id is only consumed by "
                        "destination='hf' and would be silently ignored (symmetric stray-field "
                        "rejection). Remove it or switch destination."
                    )
                if self.cloud_secret_name is not None:
                    raise ValueError(
                        "backup.cloud_secret_name is set while destination='local': it is a reserved "
                        "forward-compat field for destination='cloud' and would be silently ignored "
                        "(symmetric stray-field rejection). Remove it."
                    )
                raise ValueError(
                    "backup.destination='local' is not durable on Modal: backup_sync runs in a Modal "
                    "container with an ephemeral filesystem, so a 'local' copy is never committed to "
                    "a Volume and is destroyed when the container exits — the copy would report "
                    "success and then vanish (issue #23). 'local' is schema-ready for a future "
                    "local-runner backup path OUTSIDE Modal (the enum value is KEPT for forward-"
                    "compat); this load-time error is the fail-fast so a non-durable destination "
                    "never reaches the CPU Modal function. Use destination='hf' instead."
                )
            elif self.destination == "cloud":
                # cloud is schema-ready but NOT implemented. FIRST reject any stray hf/local field
                # (the symmetric stray-field message), THEN fail fast even for an otherwise-clean
                # cloud block so a cloud misconfig can never reach the CPU Modal function (09.1-08).
                if self.repo_id is not None:
                    raise ValueError(
                        "backup.repo_id is set while destination='cloud': repo_id is only consumed by "
                        "destination='hf' and would be silently ignored (symmetric stray-field "
                        "rejection). Remove it."
                    )
                if self.path is not None:
                    raise ValueError(
                        "backup.path is set while destination='cloud': path is only consumed by "
                        "a future local-runner backup path (not this Modal fn) and would be silently "
                        "ignored (symmetric stray-field rejection). Remove it."
                    )
                raise ValueError(
                    "backup.destination='cloud' is schema-ready but not yet implemented — only 'hf' "
                    "is wired this phase (the enum value is KEPT for forward-compat; this load-time "
                    "error is the fail-fast so a cloud misconfig never reaches the CPU Modal "
                    "function)."
                )
        # interval is only consumed by what='final+intervals'; a value under any other scope (even
        # when disabled) would be silently ignored — reject it (lean field-split, mode-agnostic).
        if self.interval is not None and self.what != "final+intervals":
            raise ValueError(
                f"backup.interval is set ({self.interval}) while backup.what is {self.what!r}: interval "
                "is ONLY consumed when what='final+intervals' and would otherwise be silently ignored "
                "(lean field-split). Remove it or set what: final+intervals."
            )
        return self


# --------------------------------------------------------------------------------------------------
# The composing top-level config.
# --------------------------------------------------------------------------------------------------


class SignetConfig(_Base):
    """Top-level signet run config — composes LTX data + signet blocks (D-04).

    ``training_dims = [W, H, F]`` is the single source of truth for both the fail-fast
    validators (CONF-02) and the dry-run synthetic batch (CONF-03 / RESEARCH.md Q3/Open-Q2).
    """

    # signet-owned single source of truth for dims.
    training_dims: tuple[int, int, int] = Field(
        ...,
        description="[width, height, frames] — drives both the validators and the dry-run batch.",
    )

    # LTX data blocks (carried as data; native object hydrated Modal-side).
    data: DataConfig
    lora: LoraConfig = Field(default_factory=LoraConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)

    # The locked training recipe (required: ``training.max_steps`` is the run-specific step budget).
    training: TrainingConfig
    # Block-swap offloader field; baseline-first (blocks_to_swap=0) per D-OFF-1.
    offload: OffloadConfig = Field(default_factory=OffloadConfig)

    # signet blocks.
    modal: ModalConfig = Field(default_factory=ModalConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    conditioning: ConditioningConfig = Field(default_factory=ConditioningConfig)
    # Audio modality block (Phase 9 a2v) — modality-extensible; all fields reserved-default off, so
    # every existing (video-only) config loads byte-identically.
    audio: AudioConfig = Field(default_factory=AudioConfig)
    dry_run: DryRunConfig = Field(default_factory=DryRunConfig)
    # Fuse-mode knobs (PR-6) — DEFAULT-OFF overwrite opt-in; every existing YAML loads unchanged.
    fuse: FuseConfig = Field(default_factory=FuseConfig)
    # BK-01 checkpoint auto-backup — DEFAULT-OFF (enabled=False), so every existing YAML loads
    # byte-identically. The Modal sync/restore consumers land in 09.1-08.
    backup: BackupConfig = Field(default_factory=BackupConfig)
    # MiniMax-H3 family block (Phase 10) — every field defaulted, so every LTX config loads
    # byte-identically. Only meaningful when model.family == 'h3'; the REVERSE guard in
    # _cross_field_checks rejects a non-default value under any other family.
    h3: H3Config = Field(default_factory=H3Config)
    # Qwen-Image-Edit-2511 family block (family #3) — every field defaulted, so every LTX and H3
    # config loads byte-identically. Only meaningful when model.family == 'qwen_edit'; the REVERSE
    # guard in _cross_field_checks rejects a non-default value under any other family.
    qwen_edit: QwenEditConfig = Field(default_factory=QwenEditConfig)
    # Base Qwen-Image T2I family block (family #5) — every field defaulted, so every other
    # family's config loads byte-identically. Only meaningful when model.family ==
    # 'qwen_image'; the REVERSE guard in _cross_field_checks rejects it elsewhere.
    qwen_image: QwenImageConfig = Field(default_factory=QwenImageConfig)
    # LTX-2.5 Stage 1 block (issue #53) — every field defaulted, so every ltx_generation == "2.3"
    # config loads byte-identically. Only meaningful when model.ltx_generation == "2.5"; the
    # REVERSE guard in _cross_field_checks rejects a non-default value under any other generation
    # (keyed on ltx_generation, NOT model.family — family stays "ltx" for both generations).
    ltx25: Ltx25Config = Field(default_factory=Ltx25Config)

    # top-level scalars mirrored from native config.
    seed: int = Field(default=42)
    # #20: the only operator-authored path in this schema that was EXEMPT from
    # validate_volume_relative_path (WR-09). It is the most-joined path in the codebase
    # (CHECKPOINTS_DIR / output_dir, e.g. modal/fns.py:787,:4144; local/runner.py:127) and the
    # WR-09 pathlib-join contract (render_checkpoint_name's own validator states it as universal)
    # means an absolute value REPLACES the CHECKPOINTS_DIR prefix rather than erroring: the run
    # would write checkpoints into the container's ephemeral filesystem,
    # `checkpoints_vol.commit()` would commit an empty subtree, and a multi-hour round's
    # checkpoints would vanish with the container — silently, at the end.
    output_dir: str = Field(
        default="outputs",
        description="Checkpoint/render subdirectory, joined as CHECKPOINTS_DIR / output_dir "
        "(modal/fns.py) or <local output root> / output_dir (local/runner.py:127). "
        "Volume-relative — routed through validate_volume_relative_path (WR-09): an absolute "
        "value would REPLACE that prefix and a '..' segment would escape it.",
    )

    @field_validator("output_dir")
    @classmethod
    def _check_output_dir(cls, v: str) -> str:
        return validate_volume_relative_path(v, field="output_dir")

    @field_validator("training_dims")
    @classmethod
    def _check_training_dims(cls, v: tuple[int, int, int]) -> tuple[int, int, int]:
        # Fires at model_validate time — fail-fast, before any GPU (CONF-02 / D-06).
        #
        # Phase 10: a PRE-SCREEN over ALL families' frame laws. Pydantic validates fields in
        # definition order and ``training_dims`` is the first field, so ``model.family`` is not yet
        # available here — the FAMILY-EXACT law is therefore re-asserted in ``_cross_field_checks``
        # below, where the family IS known. Dims invalid under EVERY law still die right here with
        # the unchanged LTX message; only a dims triple that is legal for SOME other family is
        # passed through, and the cross-field check then rejects it if the family does not match.
        #
        # Slice A adds the WAN arm, and it is the loosest of the three (%16 spatial vs %32, F%4==1
        # vs F%8==1), so it widens this screen the most. That is provably hole-free for the same
        # reason the H3 widening was: the ``else:`` arm of ``_cross_field_checks`` re-asserts
        # ``validate_training_dims`` verbatim, so an LTX config gets the identical verdict and the
        # identical message — only LATER. It was also checked rather than assumed: every dims
        # rejection case in the suite ([768,512,32], [768,512,22], width 770, height 510, and all
        # seven zero/negative triples) fails the WAN law too and therefore still dies right here.
        try:
            return validate_training_dims(v)
        except ValueError as ltx_error:
            width, height, frames = v
            try:
                # H3 shares LTX's %32 spatial rules and differs ONLY in the frame law
                # ((F-5) % 17 vs (F-1) % 8), so reuse the spatial validators verbatim.
                validate_width(width)
                validate_height(height)
                validate_h3_frames(frames)
            except ValueError:
                pass
            else:
                return (width, height, frames)
            try:
                # musubi/Wan: 16-pixel bucketing step, N*4+1 clip lengths. Neither axis is shared
                # with the two laws above, which is why 1280x720x21 — the reference method's own
                # geometry — needed a THIRD branch rather than a widened literal.
                validate_wan_training_dims(v)
            except ValueError:
                raise ltx_error from None
            return (width, height, frames)

    def resolved_lora_targets(self) -> list[str] | str:
        """The LoRA targets this run will actually inject — explicit override, else family default.

        Resolution order: an explicit ``lora.target_modules`` wins; otherwise the H3 path regex when
        ``model.family == 'h3'``, or the Qwen 14-leaf path regex when ``model.family ==
        'qwen_edit'``; otherwise the ten LTX suffixes. ``_cross_field_checks`` writes the
        result back onto ``lora.target_modules`` at config load, so this accessor and the field
        agree — a consumer may read either.

        ⚠ The qwen_edit default is a REGEX for a different reason than H3's. H3 needed the anchor to
        EXCLUDE collateral (``token_refiner.refiner_blocks.*``, 12 modules). On Qwen the 14 suffixes
        happen to be collateral-free today; the anchor is there because ai-toolkit's real inclusion
        rule is "prefix ``transformer_blocks`` AND module type in {Linear, QLinear}"
        (``lora_special.py:342-434``) and PEFT has no type filter, so the anchored path regex is the
        only faithful expression of it — correct by construction rather than by coincidence of this
        checkpoint's top-level module names.
        """
        explicit = self.lora.target_modules
        if explicit is not None:
            return explicit
        if self.model.family == "h3":
            return H3_LORA_TARGET_REGEX
        if self.model.family in ("qwen_edit", "qwen_image"):
            # SAME transformer, SAME 14 leaves (METHOD §1) — measured 840 modules / 1680
            # tensors on base Qwen-Image by the Bruno prime, this regex's own arithmetic.
            return QWEN_EDIT_LORA_TARGET_REGEX
        if self.model.family == "wan":
            # NATIVE engine only — the musubi arm never calls this (its branch above returns
            # before the write-back). The 10-Linears-per-block regex, oracle-bijection-proven.
            return WAN_LORA_TARGET_REGEX
        return list(LTX_DEFAULT_LORA_TARGETS)

    #: ``training.*`` fields a wan config may legitimately set. ``max_steps`` is signet's own
    #: accounting basis and is READ (the cost line prices from it); it is explicitly NOT passed to
    #: musubi, which is epoch-driven. Everything else in the block is overridden by the locked
    #: recipe, so declaring it is declaring a run that will not happen.
    _WAN_READABLE_TRAINING_FIELDS: ClassVar[frozenset[str]] = frozenset({"max_steps"})

    def _check_wan_recipe_overrides(self) -> None:
        """Refuse ``lora.*`` / ``training.*`` values that ``WAN_MUSUBI_RECIPE`` silently overrides.

        The lean field-split, applied to the one family that had been exempted from it. This PR
        already refuses ``data.resolution_buckets`` on wan because musubi never reads it — but
        ``lora.rank`` / ``lora.alpha`` / ``lora.target_modules`` and the whole ``training`` block
        were left free while being hard-overridden by the locked recipe.

        The failure is the quietest kind there is. An operator writes ``lora: {rank: 128, alpha:
        128}`` and ``training: {learning_rate: 1.0e-4}``; the config LOADS, the dry-run banner is
        green, the cost line prints, the run dispatches — and musubi trains rank 32 at lr 2e-4 for
        16 epochs. Nothing errors. The artifact that ships beside the adapter describes a run nobody
        performed, which is the exact defect class every other refusal in this file exists to
        prevent, and it corrupts the provenance record rather than failing.

        Defaults come off the FIELD DEFINITIONS rather than a pristine instance — instantiating one
        inside a model_validator would recurse — so a default change is covered automatically and
        this guard cannot drift out of sync (the T-10-05-T doctrine, same as the H3 family guard).
        """
        offenders: list[str] = []
        for block, model, allowed in (
            ("lora", LoraConfig, frozenset()),
            ("training", TrainingConfig, self._WAN_READABLE_TRAINING_FIELDS),
        ):
            declared = getattr(self, block)
            for name, field in model.model_fields.items():
                if name in allowed:
                    continue
                if getattr(declared, name) != field.get_default(call_default_factory=True):
                    offenders.append(f"{block}.{name}")
        if offenders:
            raise ValueError(
                f"family 'wan' does not read {offenders}. musubi owns the optimizer, the schedule "
                f"and the network — every one of these is hard-overridden by "
                f"runners/wan_musubi.WAN_MUSUBI_RECIPE (2.1) / WAN22_MUSUBI_RECIPE (2.2) (task, "
                f"network_dim, discrete_flow_shift, "
                f"max_train_epochs and the transcribed argv), so a value here does not change the "
                f"run: it changes the CONFIG THAT SHIPS BESIDE THE ADAPTER, which then describes a "
                f"run nobody performed. That is why this is refused rather than warned about "
                f"(lean field-split — no silently-ignored config block).\n"
                f"        training.max_steps is the one exception and is deliberately readable: it "
                f"is signet's accounting basis for the cost line and is NOT passed to musubi, which "
                f"is epoch-driven.\n"
                f"        To change the recipe, change WAN_MUSUBI_RECIPE / WAN22_MUSUBI_RECIPE — and that "
                f"is a ruling, "
                f"because the recipe is a transcription of a proven run, not a set of knobs."
            )

    @model_validator(mode="after")
    def _cross_field_checks(self) -> "SignetConfig":
        # Single-bucket is enforced on data.batch_size; re-assert here for a clear top-level error
        # if a future block ever carries a duplicate. (Cheap, fail-fast.)
        validate_batch_size(self.data.batch_size)
        # H3-02: resolve the FAMILY-SELECTED LoRA default and write it back, FIRST — before the a2v
        # target guard below reads it, and before any consumer ever sees the config. Writing back
        # (rather than only exposing resolved_lora_targets()) is deliberate: modal/fns.py and
        # train/validate_gate.py read cfg.lora.target_modules directly, and an H3 run that silently
        # injected the LTX-shaped list would NOT fail loud — see the LoraConfig.target_modules note.
        if self.model.family == "wan" and self.model.wan_engine == "musubi":
            # ⛔ NO WRITE-BACK ON wan+musubi. signet does not own that loop: musubi builds the
            # network itself (--network_module networks.lora_wan) and never reads
            # lora.target_modules. Stamping resolved_lora_targets() here would write a target set
            # into the config that ships beside a lora_wan adapter — a provenance record asserting
            # a set no part of the run ever used. The NATIVE engine falls through to the generic
            # write-back below and receives WAN_LORA_TARGET_REGEX (resolved_lora_targets).
            self._check_wan_recipe_overrides()
        elif self.lora.target_modules is None:
            self.lora.target_modules = self.resolved_lora_targets()
        elif not self.lora.target_modules:
            # An EXPLICITLY empty override is never a valid run — it injects zero adapters. It also
            # re-opens the exact silent failure this plan closes: both consumers spell the read
            # ``config.lora.target_modules or P1_FF_LORA_TARGETS`` (modal/fns.py, train/validate_gate.py),
            # so an empty value falls through to the LTX list — which on H3 matches 104 modules and
            # trains a wrong adapter without ever tripping loop.py's trainable-param guard.
            raise ValueError(
                "lora.target_modules is set but EMPTY: an empty target set injects no adapter at "
                "all, and the downstream `target_modules or P1_FF_LORA_TARGETS` fallback would "
                "silently substitute the LTX list (on an H3 run that trains a structurally wrong "
                "adapter without failing loud). Remove the key to take the family default, or list "
                "real targets."
            )
        # Phase 10 (H3-04) REVERSE guard — the bidirectional lean field-split, same shape as the
        # ic_lora / inpaint / a2v guards above. An H3 tunable set while the family is NOT h3 would be
        # silently ignored, so it dies at config load naming the offending field(s) and the family.
        # The defaults are read off a PRISTINE H3Config rather than a hand-written map, so a field
        # added later is covered automatically and the guard cannot drift out of sync (T-10-05-T).
        if self.model.family != "h3":
            pristine_h3 = H3Config()
            nondefault_h3 = [
                name
                for name in H3Config.model_fields
                if getattr(self.h3, name) != getattr(pristine_h3, name)
            ]
            if nondefault_h3:
                raise ValueError(
                    f"H3 field(s) {nondefault_h3} set while model.family is "
                    f"{self.model.family!r}: the h3 block (and the H3-only model IDs) is only valid "
                    f"when model.family == 'h3' (lean field-split — no silently-ignored config "
                    f"block). Remove them or set model.family: h3."
                )
        # Family #3 REVERSE guard — the same bidirectional lean field-split, same shape, same
        # PRISTINE-instance technique so a qwen_edit field added later is covered automatically and
        # the guard cannot drift out of sync with the block (T-10-05-T).
        if self.model.family != "qwen_edit":
            pristine_qe = QwenEditConfig()
            nondefault_qe = [
                name
                for name in QwenEditConfig.model_fields
                if getattr(self.qwen_edit, name) != getattr(pristine_qe, name)
            ]
            if nondefault_qe:
                raise ValueError(
                    f"qwen_edit field(s) {nondefault_qe} set while model.family is "
                    f"{self.model.family!r}: the qwen_edit block is only valid when "
                    f"model.family == 'qwen_edit' (lean field-split — no silently-ignored config "
                    f"block). Remove them or set model.family: qwen_edit."
                )
        # Family #5 REVERSE guard — same bidirectional lean field-split, same
        # PRISTINE-instance technique (T-10-05-T), same reason: no silently-ignored config block.
        if self.model.family != "qwen_image":
            pristine_qi = QwenImageConfig()
            nondefault_qi = [
                name
                for name in QwenImageConfig.model_fields
                if getattr(self.qwen_image, name) != getattr(pristine_qi, name)
            ]
            if nondefault_qi:
                raise ValueError(
                    f"qwen_image field(s) {nondefault_qi} set while model.family is "
                    f"{self.model.family!r}: the qwen_image block is only valid when "
                    f"model.family == 'qwen_image' (lean field-split — no silently-ignored "
                    f"config block). Remove them or set model.family: qwen_image."
                )
        # LTX-2.5 Stage 1 REVERSE guard #1 (issue #53) — same bidirectional lean-field-split shape
        # and the SAME pristine-instance technique as the h3/qwen_edit guards above (refutation
        # MUST-FIX: the field-DEFAULT comparison a first draft of this guard used would silently
        # stop covering a later default_factory field on Ltx25Config; the pristine instance covers
        # it automatically). Keyed on `model.ltx_generation`, NOT `model.family` — family stays
        # "ltx" for both generations (see Ltx25Config's docstring / the design's §0), so this is
        # deliberately NOT the same predicate shape as the h3/qwen_edit guards even though the
        # TECHNIQUE is identical.
        if self.model.ltx_generation != "2.5":
            pristine_ltx25 = Ltx25Config()
            nondefault_ltx25 = [
                name
                for name in Ltx25Config.model_fields
                if getattr(self.ltx25, name) != getattr(pristine_ltx25, name)
            ]
            if nondefault_ltx25:
                raise ValueError(
                    f"ltx25 field(s) {nondefault_ltx25} set while model.ltx_generation is "
                    f"{self.model.ltx_generation!r}: the ltx25 block is only valid when "
                    f"model.ltx_generation == '2.5' (lean field-split — no silently-ignored config "
                    f"block). Remove them or set model.ltx_generation: '2.5'."
                )
        # LTX-2.5 Stage 1 REVERSE guard #2 — a non-default ltx_generation makes no sense outside
        # family 'ltx' (ltx_generation is a sub-discriminator of the ltx backend, not a standalone
        # knob other families could coherently read).
        if self.model.family != "ltx" and self.model.ltx_generation != "2.3":
            raise ValueError(
                f"model.ltx_generation is {self.model.ltx_generation!r} while model.family is "
                f"{self.model.family!r}: ltx_generation is only meaningful under family 'ltx'. "
                f"Remove it or set model.family: ltx."
            )
        # wan_engine REVERSE guard (lean field-split, the ltx_generation shape): a declared
        # non-default engine under any other family would be silently ignored.
        if self.model.family != "wan" and self.model.wan_engine != "musubi":
            raise ValueError(
                f"model.wan_engine is {self.model.wan_engine!r} while model.family is "
                f"{self.model.family!r}: the engine discriminator is read only on family 'wan' "
                f"(train/wan_step.py vs the musubi runner) and would be silently ignored here. "
                f"Remove it or set model.family: wan."
            )
        if self.model.family != "wan" and (
            self.model.wan_generation != "2.1"
            or self.model.wan_task != "t2v"
            or self.model.wan_expert is not None
        ):
            raise ValueError(
                f"model.wan_generation={self.model.wan_generation!r} / "
                f"wan_task={self.model.wan_task!r} / wan_expert={self.model.wan_expert!r} while "
                f"model.family is {self.model.family!r}: these are read only on family 'wan' "
                f"(runners/wan_musubi) and would be silently ignored here. Remove them or set "
                f"model.family: wan."
            )
        # LTX-2.5 Stage 1 — split-layout fail-fast (moves a certain upstream ValueError off a
        # metered container, LTX25_UPSTREAM_DIFF.md §C: resolve_video_vae_path/
        # is_split_transformer raise with no override on a split transformer-only checkpoint).
        if (
            self.model.ltx_generation == "2.5"
            and self.ltx25.checkpoint_layout == "split"
            and self.ltx25.video_vae_path is None
        ):
            raise ValueError(
                "model.ltx_generation is '2.5' and ltx25.checkpoint_layout is 'split' but "
                "ltx25.video_vae_path is unset: a split transformer-only checkpoint has no VAE "
                "inside it, and ltx_trainer.model_loader.resolve_video_vae_path raises ValueError "
                "with no override (LTX25_UPSTREAM_DIFF.md §C). Set ltx25.video_vae_path or "
                "checkpoint_layout: monolith."
            )
        # LTX-2.5 Stage 1 — in-loop sampling refusal (issue #53 D1 deferred to Stage 2). A
        # config-load-time refusal, not just an entrypoint gap, because validation.in_loop_sampling
        # is read purely from config with no separate CLI mode.
        if self.model.ltx_generation == "2.5" and self.validation.in_loop_sampling:
            raise ValueError(
                "model.ltx_generation is '2.5' and validation.in_loop_sampling is True: in-loop "
                "sampling goes through inference/sampler.py's run_sampler, built against "
                "ltx_trainer.validation_sampler.{GenerationConfig,ValidationSampler} — REMOVED "
                "upstream at v1.2.0 (LTX25_UPSTREAM_DIFF.md §A). This is Stage 2 scope (issue #53 "
                "D1). Set validation.in_loop_sampling: false for a Stage-1 LTX-2.5 train run."
            )
        # LTX-2.5 Stage 1 — two_stage_upscale refusal (refutation LOW finding: the distilled-variant
        # two-stage upscaler is Stage-2/sampling scope, built against the SAME removed
        # ValidationSampler/ICLoraPipeline call shapes as in_loop_sampling above). Mirrors the
        # in_loop_sampling guard's shape exactly.
        if self.model.ltx_generation == "2.5" and self.validation.two_stage_upscale:
            raise ValueError(
                "model.ltx_generation is '2.5' and validation.two_stage_upscale is True: the "
                "two-stage distilled + spatial-upscaler render goes through "
                "inference/upscale.py's TI2VidTwoStagesPipeline wrapper (Stage-2/inference scope, "
                "issue #53 D1) — not touched by Stage 1. Set validation.two_stage_upscale: false "
                "for a Stage-1 LTX-2.5 train run."
            )
        # The NATIVE multi-source arm. ``data.sources`` on a native family is CONSUMED at train
        # time by data/multisource.resolve_train_corpus: a weighted mixture over per-source
        # PRECOMPUTED roots (num_repeats = MIXTURE proportion on the step-driven loop — the
        # documented divergence from musubi's epoch reading, stated on the field itself). What the
        # native path admits here is exactly what that consumer honours end-to-end TODAY:
        # ``kind: image`` sources addressed by cache identity. The video vocabulary describes
        # PREPROCESS work (windows/buckets at encode — prep/extraction.py holds the arithmetic)
        # that the per-family preprocess arms do not yet perform per source, so it is refused with
        # that boundary named rather than accepted-and-ignored.
        if self.model.family != "wan":
            if self.data.sources is not None:
                for spec in self.data.sources:
                    if spec.kind != "image":
                        if self.model.family in ("qwen_edit", "qwen_image"):
                            raise ValueError(
                                f"data.sources[{spec.id!r}] is kind 'video' while model.family is "
                                f"{self.model.family!r}: this family's frame law pins F to exactly "
                                f"1 (a video source names clips that can never train here). This "
                                f"is permanent, not pending — use kind: image sources for corpus "
                                f"balancing."
                            )
                        if self.model.family == "h3":
                            raise ValueError(
                                f"data.sources[{spec.id!r}] is kind 'video' while model.family is "
                                f"'h3': h3's encode contract carries REFERENCE-PAIRING vocabulary "
                                f"the source schema does not (reference_pair_seed / "
                                f"references_per_sample / environment_ref_last — "
                                f"fns.h3_preprocess), and how references pair PER SOURCE is an "
                                f"open design ruling, not a mechanical port — inventing a "
                                f"convention here would describe corpora nobody declared. "
                                f"kind: image sources (train-stage mixture over already-encoded "
                                f"caches) are consumed today; the per-source video encode lands "
                                f"WITH the pairing ruling. The ltx/wan arms "
                                f"(prep/ltx_source_plan, prep/wan_encode) are the pattern."
                            )
                        # ltx (either generation): the video vocabulary is CONSUMED — the
                        # preprocess arms pre-cut windows (prep/ltx_source_plan +
                        # prep/ltx_window_cut) and run the canonical encoder per source.
                    if self.model.family == "ltx":
                        # LTX's own laws (upstream parse_resolution_buckets, transcribed in
                        # notes/LTX_PREPROCESS_CONTRACT.md): W,H % 32 == 0; F % 8 == 1. The
                        # 8k+1 law is a strict subset of SourceSpec's musubi 4k+1 gate, so a
                        # value passing here always passes there — never the reverse.
                        w, h = spec.resolution
                        if w % 32 != 0 or h % 32 != 0:
                            raise ValueError(
                                f"data.sources[{spec.id!r}]: resolution {[w, h]} violates LTX's "
                                f"%32 law (parse_resolution_buckets refuses it inside the metered "
                                f"container). Declare x32 edges, e.g. [{w - w % 32}, "
                                f"{h - h % 32}]."
                            )
                        bad_frames = [f for f in spec.target_frames if f % 8 != 1]
                        if bad_frames:
                            raise ValueError(
                                f"data.sources[{spec.id!r}]: target_frames {bad_frames} violate "
                                f"LTX's F % 8 == 1 law (parse_resolution_buckets). Nearest legal "
                                f"values: {[(f - 1) // 8 * 8 + 1 for f in bad_frames]}."
                            )
                        if spec.extraction.value == "full" and spec.max_frames % 8 != 1:
                            raise ValueError(
                                f"data.sources[{spec.id!r}]: max_frames={spec.max_frames} on "
                                f"extraction 'full' violates LTX's F % 8 == 1 law — the derived "
                                f"full-clip window is floored to 8k+1 and must land on a legal "
                                f"bucket. Declare {(spec.max_frames - 1) // 8 * 8 + 1}."
                            )
                    if spec.batch_size != 1:
                        raise ValueError(
                            f"data.sources[{spec.id!r}] declares batch_size={spec.batch_size} "
                            f"while model.family is {self.model.family!r}: per-source batch_size "
                            f"is a musubi bucket-batch knob; signet's native loop is pinned to "
                            f"batch size 1 (single-bucket law, validators.validate_batch_size), "
                            f"so any other value here would be silently ignored."
                        )
            # The musubi ``[general]`` trio. All three are defaulted, so silence is the norm and
            # only a DECLARED value is refused — a non-wan config that never mentions them is
            # untouched, which is what keeps every pre-existing config byte-identical.
            nondefault_general = [
                name
                for name in _MUSUBI_GENERAL_FIELDS
                if getattr(self.data, name) != DataConfig.model_fields[name].default
                # caption_extension IS read on a native family once sources are declared: it is
                # the run-level sidecar default the per-source glob inherits (W4 preprocess).
                and not (name == "caption_extension" and self.data.sources is not None)
            ]
            if nondefault_general:
                raise ValueError(
                    f"data field(s) {nondefault_general} set while model.family is "
                    f"{self.model.family!r}: caption_extension / enable_bucket / "
                    f"bucket_no_upscale are the musubi [general] table and are read only when "
                    f"rendering a wan dataset TOML (runners/musubi_toml.render_from_config). Under "
                    f"any other family they would be silently ignored (lean field-split — no "
                    f"silently-ignored config block). Remove them or set model.family: wan."
                )
        # Issue #13's reverse guard: training.timestep_std shapes the base draw BEFORE a
        # std-consuming schedule's shift/exponential-reparameterization is applied. qwen_edit's step
        # path (train/qwen_edit_step.py) draws from ai-toolkit's discrete uniform grid instead and
        # never reads FlowMatchingSchedule's std at all (the module's own DIVERGE note) — so a
        # non-default value under that family would be silently ignored exactly like the
        # h3/qwen_edit block fields above, and dies here rather than training a run that believes it
        # set a knob that did nothing.
        if (
            self.model.family in ("qwen_edit", "qwen_image")
            and self.training.timestep_std != 1.0
        ):
            raise ValueError(
                f"training.timestep_std is {self.training.timestep_std} (non-default) while "
                f"model.family is {self.model.family!r}: that family's step path draws timesteps from "
                "ai-toolkit's discrete uniform grid (train/qwen_edit_step.py), NOT from "
                "FlowMatchingSchedule, so this value would be silently ignored. Remove it (leave at "
                "1.0) or set a family whose step path consumes it ('h3' or the LTX default)."
            )
        # The family-only MODEL IDS (they live on ModelConfig — they are model IDs, not recipe
        # knobs — but are just as silently ignored under a family that reads none of them). This ran
        # as a flat "not h3 -> reject vae_id / audio_vae_id" list until family #3, which BREAKS on
        # qwen_edit: Qwen-Image-Edit ships its VAE as a separate file and legitimately needs vae_id.
        # An allowlist PER FIELD is the shape that survives a fourth family; widening the check to
        # "any non-ltx family" instead would have silently handed LTX a no-op knob back.
        for _id_field, _allowed_families in _FAMILY_ONLY_MODEL_IDS.items():
            if (
                getattr(self.model, _id_field) is not None
                and self.model.family not in _allowed_families
            ):
                raise ValueError(
                    f"model.{_id_field} is set while model.family is {self.model.family!r}: that "
                    f"ID is only read under family "
                    f"{{{', '.join(repr(f) for f in sorted(_allowed_families))}}} and would be "
                    f"silently ignored here (lean field-split — no silently-ignored config block). "
                    f"Remove it or set a family that consumes it."
                )
        # Phase 10 (H3-04) FAMILY-EXACT geometry + budget. The field-level validators above are only
        # a both-families PRE-SCREEN (a sub-model cannot see model.family, and training_dims is
        # validated before model is), so the exact law is decided HERE, where the family is known.
        # Cross-field by nature: geometry lives on training_dims, the reference set and fidelity on
        # the h3 block, the ceiling on the h3 budget triple — the same reason the inpaint dims check
        # lives here.
        if self.model.family == "h3":
            # GPU/budget/rate COHERENCE first, before the budget prices anything: a gpu_usable_gib
            # raised above the measured A100 usable while modal_gpu still books an A100-80GB is
            # the audited escalation trap — every check below would pass against a ceiling the
            # booked card cannot honor, and the OOM would surface in a PAID container. The rate
            # guard closes the sibling hole: an escalated booking with an unchanged A100 rate
            # prints A100 money for hardware that is not an A100.
            validate_h3_gpu_budget_coherence(self.h3.modal_gpu, self.h3.gpu_usable_gib)
            validate_h3_gpu_rate_coherence(
                self.h3.modal_gpu,
                self.modal.hourly_rate_usd,
                ModalConfig.model_fields["hourly_rate_usd"].default,
            )
            validate_h3_frames(self.training_dims[2])
            validate_h3_resolution_buckets(self.data.resolution_buckets)
            # MIRROR DIRECTION (#31 finding 1, H3 audit @742b676) — H3Config._check_no_reference_
            # fields only guards the references_per_sample == 0 direction (a ref-only knob set while
            # there are no slots for it to act on); nothing guarded the OTHER direction: a 1- or
            # 2-slot config with BOTH size lists left empty passes H3Config's own validation (its
            # all-default combination is legitimate there — an LTX/qwen_edit config carries an
            # inert, all-default h3 block for free), but HERE the family is actually h3, so the
            # branch below keys on the size lists and would take the "no reference corpus declared"
            # arm — certifying the reference-free layout for a run that resolves
            # ``references_per_sample`` REAL slots per sample at preprocess/train time. Measured: a
            # 2-slot / empty-list config prices/dry-run-"proves" 7,226 rows against a realized
            # 11,162 (ceiling 13,777) — a 3,936-row understatement the free gate exists precisely to
            # catch, reopened through this exact door.
            if self.h3.references_per_sample != 0 and not (
                self.h3.character_reference_sizes or self.h3.environment_reference_sizes
            ):
                raise ValueError(
                    f"h3.references_per_sample is {self.h3.references_per_sample} but neither "
                    f"h3.character_reference_sizes nor h3.environment_reference_sizes is declared: "
                    f"the packed-sequence budget has no reference corpus to price against, so "
                    f"config load would certify the reference-free ('no corpus declared') layout "
                    f"for a run that resolves {self.h3.references_per_sample} real slot(s) per "
                    f"sample at preprocess/train time — silently understating the packed-row "
                    f"ceiling. Declare the reference size list(s), or set "
                    f"h3.references_per_sample: 0 for NO-REFERENCE (ALPHA) training."
                )
            # FRAME-COUNT BUCKETING: the declared buckets are LOAD-BEARING on the H3 path as of
            # this change. They used to be validated and then ignored, so two guards are needed
            # before anything reads them.
            parsed_buckets = [
                validate_h3_resolution_bucket(b) for b in self.data.resolution_buckets
            ]
            canvas_h, canvas_w = resolve_canvas_size(*self.h3.target_aspect)
            for bucket, (bw, bh, _bf) in zip(
                self.data.resolution_buckets, parsed_buckets, strict=True
            ):
                # (1) W x H stays decorative on the H3 path — the canvas comes from
                # h3.target_aspect, and ASPECT bucketing is a separate change (issue #1). Refuse a
                # bucket that claims a canvas this run will not use, rather than let the config
                # assert something untrue.
                if (bw, bh) != (canvas_w, canvas_h):
                    raise ValueError(
                        f"resolution_bucket {bucket!r} declares {bw}x{bh}, but h3.target_aspect="
                        f"{self.h3.target_aspect} resolves to {canvas_w}x{canvas_h} and the H3 "
                        f"encode uses ONE canvas for the whole corpus. Per-bucket aspect is not "
                        f"implemented (frame-count bucketing only) — declare every bucket at the "
                        f"run's own canvas and vary only F."
                    )
            frame_buckets = sorted({bf for (_bw, _bh, bf) in parsed_buckets})
            # (2) BACK-COMPAT. Before this change a single bucket's F was ignored, so a config
            # could carry an F that disagreed with training_dims and still load. Making buckets
            # load-bearing would silently redefine such a run. One bucket must agree.
            if len(frame_buckets) == 1 and frame_buckets[0] != self.training_dims[2]:
                raise ValueError(
                    f"resolution_buckets declares a single frame count F={frame_buckets[0]} but "
                    f"training_dims F={self.training_dims[2]}. These used to be allowed to "
                    f"disagree because the H3 leg ignored the buckets; they are now load-bearing, "
                    f"so the disagreement has to be resolved rather than silently picked between."
                )
            if self.training_dims[2] not in frame_buckets:
                raise ValueError(
                    f"training_dims F={self.training_dims[2]} is not among the declared frame "
                    f"buckets {frame_buckets}. training_dims F is the DEFAULT bucket in "
                    f"SINGLE-bucket mode, and it must be a declared bucket even under >1 bucket "
                    f"(``modal/fns.py::_row_frames`` refuses a row that names no bucket of its own "
                    f"once more than one is declared, so under >1 bucket every row must be "
                    f"explicit — this guard is what keeps training_dims F a legal choice for those "
                    f"that do)."
                )
            max_rows = max_packed_rows_for_budget(
                self.h3.gpu_usable_gib, self.h3.resident_gib, self.h3.mib_per_packed_row
            )
            if self.h3.character_reference_sizes or self.h3.environment_reference_sizes:
                # ⛔ validate_h3_reference_budget, NEVER h3_packed_seq_len on a nominal pair. Every
                # sample carries exactly references_per_sample slots, but the pairing REGIME varies
                # by design (D-10-ASYM), and the 15 pairs differ in row cost by up to 12%. At
                # reference short edge 1024 the nominal A+B pair prices at 12,362 rows and PASSES
                # while six of the twelve character-by-environment pairs are over the ceiling — so a
                # nominal-pair check passes at config load and then OOMs on the first
                # environment-bearing segment. This prices the WORST of the real pairing domain and
                # names the offending pair in the refusal (T-10-05-D).
                validate_h3_reference_budget(
                    # Price the LARGEST declared bucket, not training_dims F. VRAM peak is set by
                    # the longest target any sample may carry, so pricing the default bucket would
                    # leave a longer declared one unchecked all the way to a metered OOM.
                    target_frames=max(frame_buckets),
                    aspect=self.h3.target_aspect,
                    character_references=self.h3.character_reference_sizes,
                    environment_references=self.h3.environment_reference_sizes,
                    prompt_tokens=self.h3.prompt_tokens_estimate,
                    ref_short_edge=self.h3.reference_image_short_edge,
                    gpu_usable_gib=self.h3.gpu_usable_gib,
                    resident_gib=self.h3.resident_gib,
                    mib_per_packed_row=self.h3.mib_per_packed_row,
                    references_per_sample=self.h3.references_per_sample,
                )
            else:
                # No reference corpus declared. There is then exactly ONE possible layout, so worst
                # == nominal trivially and this is NOT the nominal-pair hole above. It still must be
                # priced: the 124f NO-REFERENCE t2v baseline is 37,806 rows against a ~13,777-row
                # ceiling, so campaign length busts the budget even with zero references — leaving a
                # reference-free H3 config unchecked would hand that OOM straight to a metered A100.
                layout = h3_packed_seq_len(
                    # largest declared bucket — see the reference branch above
                    max(frame_buckets),
                    self.h3.target_aspect,
                    (),
                    self.h3.prompt_tokens_estimate,
                    self.h3.reference_image_short_edge,
                )
                validate_h3_seq_len_budget(layout.total, max_rows)
            # NO-REFERENCE (ALPHA) cross-block guard: reference_subject_ids selects which manifest
            # row supplies a render's reference slots — with zero slots there is nothing to select,
            # and h3_sample refuses no-reference rendering outright (the pinned diffusers ref2va
            # workflow is reference-conditioned), so a value here could only ever be silently
            # ignored. Same lean-field-split shape as the mask/audio condition-kind guard below;
            # cross-field (h3 block vs validation block), so it lives here.
            if self.h3.references_per_sample == 0 and self.validation.reference_subject_ids:
                raise ValueError(
                    f"validation.reference_subject_ids "
                    f"{list(self.validation.reference_subject_ids)} is set while "
                    f"h3.references_per_sample is 0 (NO-REFERENCE, ALPHA): there are no reference "
                    f"slots for it to select, and no-reference `--mode sample` is refused outright "
                    f"(lean field-split — no silently-ignored config block). Remove it."
                )
            # #20 (training_dims[0:2] validated-but-unconsumed under h3) — training_dims W/H pass
            # the %32 pre-screen but are NEVER what h3_train dispatches: the trained canvas comes
            # from h3.target_aspect ALONE (modal/fns.py, resolve_canvas_size(*target_aspect));
            # h3_train threads training_dims[2] (frames) only. A declared W/H that disagrees with
            # what target_aspect actually resolves to would load clean and the training card would
            # record a resolution the run never trained at — the twin of #1's resolution_buckets
            # finding on the same geometry field (do NOT thread training_dims[0:2] into the encode
            # here; that is #1's design work — this is the cross-check that catches the divergence
            # either way, and becomes the regression test once #1 lands).
            _canvas_h, _canvas_w = resolve_canvas_size(*self.h3.target_aspect)
            _declared_w, _declared_h = self.training_dims[0], self.training_dims[1]
            if (_declared_w, _declared_h) != (_canvas_w, _canvas_h):
                raise ValueError(
                    f"training_dims declares a {_declared_w}x{_declared_h} canvas, but "
                    f"h3.target_aspect {tuple(self.h3.target_aspect)} resolves (via "
                    f"resolve_canvas_size) to {_canvas_w}x{_canvas_h} — h3_train threads "
                    f"training_dims[2] (frames) only, so these two validated fields can silently "
                    f"diverge and the training card would record a resolution this run never "
                    f"actually trained at (#20). Set training_dims to "
                    f"({_canvas_w}, {_canvas_h}, {self.training_dims[2]}) to match target_aspect, "
                    f"or set h3.target_aspect so it resolves to {_declared_w}x{_declared_h} (try "
                    f"target_aspect: [{_declared_w}, {_declared_h}] if that ratio is what you "
                    f"intend)."
                )
            # #4 — training_dims[2] (the TRAINED frame count) and MiniMax-H3's RENDERABLE band are
            # DISJOINT laws: 17n+5 (training) vs the 5-15s @ 24fps generation band
            # (inference/h3_pipeline_source.py, D-10-DEF-15). A legal training bucket — this
            # campaign's 22, or a still-frame campaign's 5 — can be UNRENDERABLE, and today that is
            # discovered only at `--mode sample`, after training has already been paid for. This is
            # a NOTICE, not a refusal: training short and rendering longer is a legitimate design
            # (a still-trained adapter evaluated on a longer clip is a real experiment).
            _low, _high = h3_renderable_frame_bounds()
            _aligned = h3_aligned_num_frames(self.training_dims[2])
            if not _low <= _aligned <= _high:
                _waiver = (
                    "validation.allow_offband_frame_count is already set, so the render-time "
                    "band refusal is waived for this config."
                    if self.validation.allow_offband_frame_count
                    else "validation.allow_offband_frame_count can waive the render-time band "
                    "refusal if you deliberately want to render at the trained length."
                )
                print(
                    f"[signet] NOTE: training_dims F={self.training_dims[2]} (aligns to "
                    f"{_aligned} frames) is outside MiniMax-H3's renderable band ({_low}-{_high} "
                    "frames, inference/h3_pipeline_source.h3_renderable_frame_bounds()). This run "
                    "is trainable but its trained length cannot be sampled directly; `--mode "
                    "sample` will need validation.frame_count inside that band. Choosing that "
                    f"length is an eval-design decision (D-10-DEF-15). {_waiver}",
                    file=sys.stderr,
                )
        elif self.model.family == "qwen_edit":
            # Family #3 FAMILY-EXACT geometry. Note what is NOT here: no pre-screen was widened for
            # qwen_edit, and none needed to be. Its frame law (F == 1 exactly) is a strict SUBSET of
            # LTX's ((F - 1) % 8 == 0, which admits 1), and its spatial rule is LTX's %32 verbatim —
            # so every qwen-legal geometry already passes the field-level pre-screens untouched.
            # The consequence runs the other way and is the whole reason this arm exists: an F of 9
            # sails through the pre-screen WITH LTX'S BLESSING and would reach the packer as a
            # nine-frame video request against an image model. These two lines are the only guard.
            validate_qwen_edit_frames(self.training_dims[2])
            validate_qwen_edit_resolution_buckets(self.data.resolution_buckets)
            # The chained-edit rank/alpha lock (rank == alpha == 42 across every round). CPU, at
            # config load, before any dispatch — a rank change mid-chain re-shapes lora_A/lora_B, so
            # it must be caught here and not by a partial state-dict load in a metered container.
            validate_qwen_edit_rank_alpha_lock(self.lora, self.qwen_edit, self.training)
            # Coverage over the FOURTEEN dual-stream leaves, on the RESOLVED targets — so it guards
            # the explicit override and the family default alike. Reads the written-back value from
            # the top of this method, which is why the write-back has to happen first.
            validate_qwen_edit_lora_coverage(self.resolved_lora_targets())
            # Chain INTERLOCK: covering all fourteen is enough for a fresh round but NOT for a warm
            # start. should_warm_start (train/loop.py:177-189) is a weights-only load at step 0, so
            # the resumed adapter must be shape-identical end to end — a SUPERSET re-shapes nothing
            # yet still changes the module set, and the extra modules would load from nothing.
            if self.training.init_adapter_path is not None:
                if self.lora.target_modules != QWEN_EDIT_LORA_TARGET_REGEX:
                    raise ValueError(
                        f"training.init_adapter_path is set "
                        f"({self.training.init_adapter_path!r}) but lora.target_modules is not the "
                        f"qwen_edit family default: a chained round must be SHAPE-IDENTICAL to the "
                        f"round it resumes, and covering all fourteen leaves is not the same as "
                        f"matching the module set (a superset warm-starts its extra modules from "
                        f"nothing). Remove the lora.target_modules override so the family default "
                        f"is used, or drop init_adapter_path to train a fresh adapter."
                    )
            # LTX reference-control modes are structurally foreign here: qwen_edit conditioning is
            # the multi-SLOT control-image mechanism declared on the qwen_edit block (encoded
            # through BOTH the VL encoder and the VAE), not a ConditioningStrategy mode. A
            # non-'none' mode would select machinery this family has none of.
            if self.conditioning.mode != "none":
                raise ValueError(
                    f"conditioning.mode is {self.conditioning.mode!r} while model.family is "
                    f"'qwen_edit': the LTX reference-control modes (single_frame / multi_frame / "
                    f"ic_lora / inpaint / audio_to_video) have no qwen_edit implementation — this "
                    f"family's conditioning is the multi-slot CONTROL-IMAGE mechanism declared on "
                    f"the qwen_edit block (control_slots / control_area_px / condition_area_px). "
                    f"Set conditioning.mode: none and configure the slots there."
                )
            # validation.frame_count defaults to 49 (an LTX clip length), so a qwen_edit config that
            # simply omits the validation block would request a 49-FRAME render from an image model.
            # Defaulting per-family would be the wrong fix — `validation` is shared, and a
            # family-conditional default is invisible in the YAML. Make the operator state it.
            if self.validation.frame_count != 1:
                raise ValueError(
                    f"validation.frame_count is {self.validation.frame_count} while model.family "
                    f"is 'qwen_edit': Qwen-Image-Edit is an IMAGE model and renders exactly one "
                    f"frame. The shared default is 49 (an LTX clip length), so this fires on a "
                    f"config that merely OMITS the validation block rather than one that gets it "
                    f"wrong. Set validation.frame_count: 1."
                )
            # A cached text embedding is computed ONCE per (caption, control) key, so a per-step
            # caption dropout can never reach it. ai-toolkit resolves the collision by HARD-DISABLING
            # caption dropout under caching (dataloader_mixins.py:402,417) — i.e. it silently trains
            # at rate 0. Refuse at config load instead; a knob that reads as set and behaves as unset
            # is the exact class the lean field-split exists to kill.
            # ⛔ REFUSED OUTRIGHT, not conditionally on caching. The earlier form of this check
            # fired only under `cache_text_embeddings: true` and offered `false` as the remedy —
            # and that remedy DOES NOT WORK. `cache_text_embeddings` has exactly one runtime
            # consumer in this tree (the re-encode SKIP at modal/fns.py:5560, inside
            # qwen_edit_preprocess); it does not switch training to live text encoding. Nothing
            # anywhere supplies `empty_text_conditions`, which is what
            # conditioning/qwen_edit.py:824 needs the moment a dropout draw fires.
            #
            # So an operator who hit the old refusal and followed its instruction got a config that
            # LOADS, dry-runs green, passes the cost gate, boots an A100, pays the ~40.9 GiB
            # transformer load + qfloat8 + LoRA inject, trains to roughly step 20 of 5000, and then
            # raises — eleven times over, because the train stage carries
            # retries=modal.Retries(max_retries=10) with single_use_containers=True. Eleven full
            # container starts, zero usable steps, and the config was following our own advice.
            #
            # A remedy that costs eleven A100 starts is worse than no remedy. Until an
            # empty-caption encode exists, the honest answer is that this family cannot do caption
            # dropout at all.
            if self.qwen_edit.caption_dropout_rate > 0.0:
                raise ValueError(
                    "qwen_edit.caption_dropout_rate > 0 is not supported on this family. Caption "
                    "dropout needs an EMPTY-CAPTION text payload to substitute in, and nothing in "
                    "this tree produces one — QwenEditStrategy.empty_text_conditions defaults to "
                    "None and no caller sets it, so the first dropout draw raises inside the "
                    "training step (conditioning/qwen_edit.py:824). This is refused at config load "
                    "because the failure would otherwise land AFTER the ~40.9 GiB load on a metered "
                    "A100, and repeat ten more times under the stage's retry policy.\n"
                    "        Set caption_dropout_rate: 0.0. Note this REPRODUCES the production "
                    "chain rather than departing from it: every proven house run trained at an "
                    "effective 0 anyway, because ai-toolkit hard-disables caption dropout whenever "
                    "cache_text_embeddings is on (dataloader_mixins.py:402,417) and all three "
                    "production Qwen chains ran with caching enabled.\n"
                    "        WHAT WOULD LAND IT: have qwen_edit_preprocess encode the empty caption "
                    "once into qwen_edit_conditions/ under a reserved key, and thread it as "
                    "QwenEditStrategy(empty_text_conditions=...) at modal/fns.py:5894. Do NOT reach "
                    "for cache_text_embeddings: false — that flag gates a preprocess-side re-encode "
                    "SKIP and has no training-side effect whatsoever."
                )
            # Price the packed sequence ALWAYS; refuse only against a ceiling someone MEASURED.
            # The layout call is not optional even with the ceiling disabled: it is what validates
            # control_slots against the ai-toolkit 1..3 cap and prompt_tokens_estimate positivity,
            # and it is what the dry-run banner reports. See QwenEditConfig.max_packed_rows for why
            # there is no derived ceiling here and why the banner must print
            # "ceiling=DISABLED (unmeasured)" rather than a headroom number.
            layout = qwen_edit_packed_layout(self.training_dims, self.qwen_edit)
            if self.qwen_edit.max_packed_rows:
                validate_qwen_edit_row_budget(layout.total, self.qwen_edit.max_packed_rows)
        elif self.model.family == "qwen_image":
            # Family #5 FAMILY-EXACT geometry — the identical subset relationship to the LTX
            # pre-screens as qwen_edit's arm above, and the identical lone guard: an F of 9 rides
            # LTX's law through the pre-screen and only this pin stops it.
            validate_qwen_image_frames(self.training_dims[2])
            validate_qwen_image_resolution_buckets(self.data.resolution_buckets)
            # NO rank/alpha chain lock on this family — see QwenImageConfig's docstring. The prime
            # varies rank by purpose; the lock belongs to the chain that consumes the prime.
            # Coverage over the SAME fourteen dual-stream leaves (same transformer, METHOD §1).
            validate_qwen_edit_lora_coverage(self.resolved_lora_targets())
            # Chain INTERLOCK, unchanged in shape: a warm start must be shape-identical end to end.
            if self.training.init_adapter_path is not None:
                if self.lora.target_modules != QWEN_EDIT_LORA_TARGET_REGEX:
                    raise ValueError(
                        f"training.init_adapter_path is set "
                        f"({self.training.init_adapter_path!r}) but lora.target_modules is not "
                        f"the family default: a warm start must be SHAPE-IDENTICAL to the adapter "
                        f"it resumes, and covering all fourteen leaves is not the same as "
                        f"matching the module set (a superset warm-starts its extra modules from "
                        f"nothing). Remove the lora.target_modules override, or drop "
                        f"init_adapter_path."
                    )
            # T2I has NO conditioning mechanism AT ALL — stronger than qwen_edit's refusal (whose
            # conditioning lives on its block): there is no qwen_image counterpart anywhere.
            if self.conditioning.mode != "none":
                raise ValueError(
                    f"conditioning.mode is {self.conditioning.mode!r} while model.family is "
                    f"'qwen_image': base Qwen-Image is TEXT-TO-IMAGE and has no conditioning "
                    f"mechanism of any kind — no LTX reference-control modes, and no control "
                    f"slots either (those are qwen_edit). Set conditioning.mode: none; if you "
                    f"want image conditioning, you want model.family: qwen_edit."
                )
            # validation.frame_count defaults to 49 (an LTX clip length) — same trap, same fix.
            if self.validation.frame_count != 1:
                raise ValueError(
                    f"validation.frame_count is {self.validation.frame_count} while model.family "
                    f"is 'qwen_image': base Qwen-Image is an IMAGE model and renders exactly one "
                    f"frame. The shared default is 49 (an LTX clip length), so this fires on a "
                    f"config that merely OMITS the validation block. Set "
                    f"validation.frame_count: 1."
                )
            # caption_dropout_rate is ALLOWED here — the deliberate divergence from qwen_edit's
            # outright refusal, documented on the field: the preprocess arm caches the encoded
            # EMPTY caption, so the swap has a real cached operand, and the strategy raises
            # loudly if it is absent rather than training silently at rate 0.
            # Price the packed sequence ALWAYS; refuse only against a MEASURED ceiling.
            layout = qwen_image_packed_layout(self.training_dims, self.qwen_image)
            if self.qwen_image.max_packed_rows:
                validate_qwen_edit_row_budget(layout.total, self.qwen_image.max_packed_rows)
        elif self.model.family == "wan":
            # Wan 2.2 (A14B, two experts) — the generation's own rules, each a refusal rather
            # than a default: which expert a run trains is a declared fact, never inferred from
            # a filename, and the CLIP slot that 2.1 REQUIRES is one 2.2 has no consumer for.
            if self.model.wan_generation == "2.2":
                if self.model.wan_engine != "musubi":
                    raise ValueError(
                        "model.wan_generation is '2.2' with wan_engine 'native': signet's native "
                        "wan loop (train/wan_step.py) loads ONE Wan 2.1 DiT and has no expert "
                        "registry, boundary-masked loss or expert switch (Lane 2 Step 2 — the "
                        "flimmer port). Use wan_engine: musubi, whose 2.2 recipe is the proven "
                        "lora-gym method."
                    )
                if self.model.wan_expert is None:
                    raise ValueError(
                        "model.wan_generation is '2.2' but model.wan_expert is unset: a Wan 2.2 "
                        "concept is TWO runs, one LoRA per expert, and each run must declare "
                        "which side of the timestep boundary it trains ('high' or 'low'). It is "
                        "not inferred from model_id — the entrypoint cross-checks the two."
                    )
                if self.model.clip_id:
                    raise ValueError(
                        f"model.clip_id is {self.model.clip_id!r} under wan_generation '2.2': "
                        f"Wan 2.2 A14B has no open-CLIP branch and neither musubi cache pass nor "
                        f"wan_train_network.py receives --clip for it (lora-gym "
                        f"train_wan22_i2v.py:397,405-421). Remove clip_id — a config naming a "
                        f"component no part of the run reads is the lean-field-split failure."
                    )
            else:
                if self.model.wan_expert is not None:
                    raise ValueError(
                        f"model.wan_expert is {self.model.wan_expert!r} under wan_generation "
                        f"'2.1': Wan 2.1 has ONE DiT and no expert boundary, so the value would "
                        f"be silently ignored. Remove it or set wan_generation: '2.2'."
                    )
                if self.model.wan_task != "t2v":
                    raise ValueError(
                        f"model.wan_task is {self.model.wan_task!r} under wan_generation '2.1': "
                        f"the locked 2.1 recipe is t2v-14B (runners/wan_musubi.WAN_MUSUBI_RECIPE) "
                        f"and has no i2v arm. Set wan_generation: '2.2' for i2v-A14B."
                    )
            # NATIVE-engine requirements first (W5): diffusers component DIRECTORIES + the
            # pipeline root (tokenizer), the qwen_image shape — the musubi engine keeps its
            # single-file ids untouched.
            if self.model.wan_engine == "native":
                missing_ids = [
                    name
                    for name in ("model_id", "vae_id", "text_encoder_id", "pipeline_root_id")
                    if not getattr(self.model, name)
                ]
                if missing_ids:
                    raise ValueError(
                        f"model.wan_engine is 'native' but model.{missing_ids} are unset: the "
                        f"native engine loads diffusers components under WEIGHTS_DIR "
                        f"(transformer/vae/text_encoder dirs of a Wan2.1 diffusers snapshot) and "
                        f"the umT5 TOKENIZER from the pipeline root (<root>/tokenizer/). Set all "
                        f"four, e.g. pipeline_root_id: wan2.1-diffusers."
                    )
                if self.training.timestep_std != 1.0:
                    raise ValueError(
                        "training.timestep_std is non-default while wan_engine is 'native': the "
                        "native wan step draws sigma UNIFORM on the 1/1000 grid (the oracle's own "
                        "ss_timestep_sampling=sigma path, train/wan_step.py) and never reads "
                        "FlowMatchingSchedule — the value would be silently ignored."
                    )
            # Family #4 (slice A) FAMILY-EXACT geometry. musubi's law, not LTX's — 16-pixel
            # bucketing and N*4+1 clip lengths. The pre-screen already accepted this triple under
            # SOME law; this decides WHICH.
            validate_wan_training_dims(self.training_dims)
            # (a) A wan run's dataset IS the source list. musubi reads a [[datasets]] array and has
            #     no single-root form to fall back on, so a wan config without sources declares no
            #     corpus at all — and the flat preprocessed_data_root cannot stand in for one
            #     without inventing a resolution, an extraction mode and a cache identity.
            if not self.data.sources:
                raise ValueError(
                    "model.family is 'wan' but data.sources is absent: the musubi dataset TOML IS "
                    "the source list ([[datasets]] blocks), and data.preprocessed_data_root alone "
                    "declares no corpus — deriving one block from it would invent a resolution, an "
                    "extraction mode and a cache identity nobody wrote. Declare data.sources (see "
                    "configs/wan21_kaboom.example.yaml)."
                )
            # (b) resolution_buckets is signet's PRECOMPUTED-latents bucket set. musubi does its own
            #     bucketing from each source's `resolution` AREA BUDGET, so a bucket list here is
            #     read by nobody. It has a default_factory, so silence is the norm and only a
            #     DECLARED value is refused — the same reverse-guard shape as the h3/qwen_edit
            #     blocks above, for the same lean-field-split reason.
            if self.data.resolution_buckets != DataConfig.model_fields["resolution_buckets"].default_factory():
                raise ValueError(
                    f"data.resolution_buckets {self.data.resolution_buckets} is set while "
                    f"model.family is 'wan': musubi buckets from each source's own `resolution` "
                    f"area budget and never reads this list, so the value would be silently "
                    f"ignored (lean field-split — no silently-ignored config block). Remove the "
                    f"key; declare the geometry per source in data.sources."
                )
            # (c) training_dims must RESTATE THE LARGEST DECLARED VIEW. On every other family
            #     training_dims IS the geometry; on wan the geometry lives per-source and the
            #     runner reads it from the rendered TOML, so this field's only remaining job is to
            #     be the view signet PRICES in the cost line and the dry-run banner. Left free it
            #     would be a fourth geometry the run never assembles — a priced number an operator
            #     cannot check against the artifact. Pinning it to the largest view keeps the
            #     estimate conservative (the most expensive thing this run will actually build) and
            #     is the property tests/test_musubi_toml_render.py already asserts of the reference
            #     config; this makes it a law rather than a fixture's habit.
            #     ⚠ ``full`` reads max_frames and IGNORES target_frames (which SourceSpec refuses
            #     to let it carry at all), so a full-mode source's clip length must come from
            #     max_frames or it prices as a single frame — a 129-frame view costed as 1/129th of
            #     itself, which is the exact under-pricing this law exists to prevent. An image
            #     source has no temporal axis and is 1.
            # ⛔ THE VIEW IS FLOORED TO %16, because that is the view musubi will actually build.
            #
            # Comparing the DECLARED resolution deadlocked the config against the %16 law three
            # lines above (validate_wan_training_dims). Whenever the largest view is a non-%16
            # resolution — the exact case musubi_resolution_warnings exists to PERMIT — no value of
            # training_dims satisfied both: [640, 360, 45] died on "invalid height 360 … declare
            # 352", and [640, 352, 45] died here on "not the largest view ([640, 360, 45])". The
            # operator was handed two errors each demanding what the other forbids, and the only
            # escape was editing the source resolution — precisely the refusal the warning path was
            # written not to impose.
            #
            # Flooring resolves it in the direction that keeps the number HONEST: training_dims is
            # the view signet prices, musubi trains the floored one, so the priced number should be
            # the floored one too. The source keeps [640, 360] with its warning, as designed.
            views = [
                (
                    s.resolution[0] - s.resolution[0] % MUSUBI_RESOLUTION_STEP,
                    s.resolution[1] - s.resolution[1] % MUSUBI_RESOLUTION_STEP,
                    s.max_frames
                    if s.extraction is ExtractionMode.FULL
                    else max(s.target_frames, default=1),
                )
                for s in self.data.sources
            ]
            largest = max(views, key=lambda v: v[0] * v[1] * v[2])
            if tuple(self.training_dims) != largest:
                raise ValueError(
                    f"training_dims {list(self.training_dims)} is not the largest view declared in "
                    f"data.sources ({list(largest)}; all views: {views}). On family 'wan' the "
                    f"geometry lives PER SOURCE — musubi reads it from the rendered TOML — so "
                    f"training_dims' only job is to name the view signet prices in the cost line "
                    f"and the dry-run banner. A value that is not one of the declared views prices "
                    f"something this run never assembles."
                )
        else:
            # LTX family: re-assert the EXACT LTX law that the widened pre-screens deliberately let
            # through, so the widening created no hole. Identical messages, identical verdicts — an
            # LTX config sees byte-identical behaviour to before Phase 10.
            validate_training_dims(self.training_dims)
            validate_resolution_buckets(self.data.resolution_buckets)
        # Multi-frame keyframe indices need training_dims (F = training_dims[2]) to range-check, so
        # the per-item frame_index / strength validation lives here on SignetConfig, not on the
        # ConditioningConfig sub-model (REF-02 / D-6-FAILFAST).
        validate_conditioning_items(self.conditioning.conditioning_items, self.training_dims)
        # WR-05: the CONSUMER of conditioning_items is the SAMPLE path, which renders
        # validation.frame_count frames (_generation_kwargs: num_frames = v.frame_count) — NOT
        # training_dims F. A frame_index legal for training_dims but beyond the sample render
        # (e.g. F=49, frame_count=25, frame_index=48) would target a latent frame past the render
        # and only fail (or silently mis-condition) on the metered GPU. Bound by BOTH, fail-fast.
        if self.conditioning.mode == "multi_frame" and self.conditioning.conditioning_items:
            sample_frames = self.validation.frame_count
            for i, item in enumerate(self.conditioning.conditioning_items):
                if not (0 <= item.frame_index <= sample_frames - 1):
                    raise ValueError(
                        f"invalid conditioning_items[{i}].frame_index {item.frame_index}: must be "
                        f"in range 0..{sample_frames - 1} of the SAMPLE render "
                        f"(validation.frame_count = {sample_frames}) — the sample path renders "
                        f"frame_count frames, not training_dims F = {self.training_dims[2]}. "
                        f"Raise validation.frame_count or move the keyframe inside the render."
                    )
        # D-7-BASEVAR (REF-03): the DISTILLED base variant renders through the distilled two-stage
        # inference path (validation.two_stage_upscale -> inference/upscale.run_two_stage, which loads
        # the ltx-2.3-22b-distilled checkpoint + 2x spatial upscaler). Pairing a distilled model_id
        # with the DEV single-stage sample path (two_stage_upscale == False -> the ValidationSampler
        # run_sampler flow) would silently render the wrong substrate on a metered GPU. Fail fast at
        # config load: a distilled base REQUIRES the distilled inference path. (model_id already
        # switches dev/distilled by filename — cross-field, so it lives here, not on ConditioningConfig.)
        # LTX-2.5 EXEMPTION (issue #53 Stage 1): this D-7-BASEVAR pairing is a fact about the
        # LTX-2.3 dev/distilled inference paths specifically (ValidationSampler single-stage vs
        # TI2VidTwoStagesPipeline two-stage) — both REMOVED/rebuilt upstream at v1.2.0
        # (LTX25_UPSTREAM_DIFF.md §A). A 2.5 "distilled"-named checkpoint, if one exists, would
        # pair with Stage-2 machinery this design does not touch; forcing two_stage_upscale: true
        # on it would only trip the guard directly above (refused outright for gen 2.5). Scoping
        # this check to gen 2.3 — rather than exempting a 2.5 distilled filename from BOTH guards
        # silently — keeps the 2.3 law exact and lets the 2.5 guard be the one that speaks for 2.5.
        if (
            self.model.ltx_generation == "2.3"
            and "distilled" in self.model.model_id
            and not self.validation.two_stage_upscale
        ):
            raise ValueError(
                f"invalid pairing: model.model_id {self.model.model_id!r} is the DISTILLED base "
                f"variant but validation.two_stage_upscale is False (the dev single-stage sample "
                f"path). The distilled variant must be paired with the distilled inference path — "
                f"set validation.two_stage_upscale: true (the two-stage distilled + spatial-upscaler "
                f"render). The dev single-stage path is for the dev base only (D-7-BASEVAR)."
            )
        # Phase 9 (INPAINT) ÷64 dims rule — STRICTER than the video-wide %32 rule, inpaint-mode
        # ONLY (every other mode keeps %32 unchanged). Cross-field: mode lives on conditioning,
        # dims/buckets on training_dims/data — so the check lives here, fail-fast at config load,
        # before any GPU (the GATE-SPEC rev-2 CPU gate). Applied to BOTH the resolution buckets
        # (what preprocess/training actually shape) and training_dims (what the dry-run synthetic
        # batch shapes) so the dry-run always exercises inpaint-legal dims.
        # [precedent] prior-project HANDOFF-2026-06-30-NIGHT '÷64 required for inpaint; validated by the
        # smoke' — all precedent-validated inpaint dims are ÷64 (1280x704 / 512x384 are clean).
        if self.conditioning.mode == "inpaint":
            validate_inpaint_dims(self.training_dims)
            validate_inpaint_resolution_buckets(self.data.resolution_buckets)
            # The VALIDATION render dims must ALSO satisfy ÷64 + 8n+1 (masked-render gap, pre-build
            # audit): run_mask_condition_sampler re-enforces this Modal-side at render time —
            # checking here moves the failure PRE-dispatch (CPU, zero-spend), same fail-fast
            # doctrine as the two lines above.
            validate_inpaint_dims(
                (self.validation.width, self.validation.height, self.validation.frame_count)
            )
        else:
            # #20 (the only `major` in the bundle) — the RENDER triple (validation.width/height/
            # frame_count) previously carried only `ge=` bounds outside inpaint mode (see the
            # field definitions above): a render triple invalid under every family's law loaded
            # clean and only died raw inside inference/sampler.py:88-92 on a metered GPU. It gets
            # the SAME family-appropriate law training_dims already gets, applied HERE rather than
            # on ValidationConfig because the correct law depends on model.family, which a
            # sub-model cannot see. `validate_training_dims` is deliberately NOT reused for h3 (its
            # (F-1)%8 frame law is the WRONG one — H3's render frame law is the renderability band,
            # not 17n+5).
            _render_triple = (
                self.validation.width,
                self.validation.height,
                self.validation.frame_count,
            )
            if self.model.family == "h3":
                validate_width(_render_triple[0])
                validate_height(_render_triple[1])
                # Aligns internally and honours the SAME allow_offband_frame_count waiver
                # h3_sample reads at render time (modal/fns.py), so a config that would die inside
                # `MiniMaxH3Ref2VASetupStep` — AFTER both 61.7 GiB loads — now dies here instead,
                # at zero spend, with the identical verdict and the identical waiver.
                #
                # ``assert_h3_frame_count_is_renderable`` raises ``RuntimeError`` (it also runs
                # OUTSIDE pydantic, at render time) — pydantic validators only special-case
                # ValueError/AssertionError, so re-raise as ValueError with the identical message
                # or `load_config`'s documented "raises pydantic.ValidationError" contract breaks.
                try:
                    assert_h3_frame_count_is_renderable(
                        _render_triple[2],
                        where="validation.frame_count",
                        allow_offband=self.validation.allow_offband_frame_count,
                    )
                except RuntimeError as exc:
                    raise ValueError(str(exc)) from exc
            elif self.model.family in ("qwen_edit", "qwen_image"):
                # frame_count is already forced to exactly 1 above (both are image families);
                # the spatial rule is LTX's %32 verbatim — neither family has a render-geometry
                # law of its own beyond that.
                validate_width(_render_triple[0])
                validate_height(_render_triple[1])
            else:
                validate_training_dims(_render_triple)
        # Phase 9 lean field-split, cross-block: each validation-sample condition KIND is tied to a
        # conditioning.mode ('mask' -> inpaint held-out masked render; 'audio' -> a2v driving-audio
        # render). Under any other mode the sample path has no machinery for that kind, so the
        # condition would be silently ignored on a metered render — reject at config load (no
        # silently-ignored config block; same doctrine as the ic_lora reverse guards).
        _condition_kind_mode = {"mask": "inpaint", "audio": "audio_to_video"}
        for i, sample in enumerate(self.validation.samples):
            for cond in sample.conditions:
                required = _condition_kind_mode.get(cond.type)
                if required is not None and self.conditioning.mode != required:
                    raise ValueError(
                        f"validation.samples[{i}] carries a {cond.type!r} condition while "
                        f"conditioning.mode is {self.conditioning.mode!r}: the {cond.type!r} "
                        f"condition kind is a {required!r}-mode feature and would be silently "
                        f"ignored in any other mode (lean field-split). Remove the sample or set "
                        f"conditioning.mode: {required}."
                    )

        # Phase 9 (AUDIO-TO-VIDEO) cross-field guards (GATE-SPEC rev 2 item 2/3). All are fail-fast at
        # config load, before any GPU (mode lives on conditioning, the audio block + lora on
        # SignetConfig — so the checks live here, cross-field).
        audio_field_defaults = {
            "is_generated": False,
            "with_audio": False,
            "audio_latents_dir": "audio_latents",
            "generate_audio": False,
        }
        if self.conditioning.mode == "audio_to_video":
            # (a) the cross-modal audio->video attention LoRA targets MUST be present, or the adapter
            #     is structurally blind to the audio ("the #1 silent a2v failure", GATE-SPEC item 3).
            validate_a2v_lora_targets(self.lora.target_modules)
            # (b) the audio latents the A2VStrategy reads must actually get encoded: require the
            #     with_audio preprocess flag so a2v can never silently run on a video-only encode.
            if not self.audio.with_audio:
                raise ValueError(
                    "conditioning.mode == 'audio_to_video' but audio.with_audio is False: the a2v "
                    "strategy reads audio_latents/, which the canonical `--mode preprocess` encode "
                    "only writes when with_audio is True. Set audio.with_audio: true (fail-fast — a "
                    "video-only encode would leave the audio source missing at train time)."
                )
            # (c) a2v derives conditioning from the frozen audio branch, NOT from first-frame
            #     conditioning or single-frame reference images — reject non-default values (same
            #     silently-ignored-knob class as the inpaint / ic_lora reverse guards).
            if self.conditioning.first_frame_conditioning_p != 1.0:
                raise ValueError(
                    "first_frame_conditioning_p is non-default while mode == 'audio_to_video': the "
                    "a2v path conditions on the frozen audio branch, not first-frame conditioning, "
                    "so the value would be silently ignored (lean field-split). Remove it."
                )
            if self.conditioning.first_frame_conditioning_strength != 1.0:
                raise ValueError(
                    "first_frame_conditioning_strength is non-default while mode == "
                    "'audio_to_video': it is consumed by NO a2v path, so the value would be "
                    "silently ignored (lean field-split). Remove it."
                )
            if self.conditioning.reference_images:
                raise ValueError(
                    "reference_images is non-empty while mode == 'audio_to_video': the a2v path "
                    "consumes no single-frame reference images — driving-audio test renders are "
                    "requested via validation.samples[].conditions (type: audio) instead (lean "
                    "field-split). Remove it."
                )
            # (d) audio_latents_dir is DEAD: it documents a consumer (A2VStrategy.get_data_sources)
            #     that does not read it — conditioning/a2v.py:118 hardcodes the literal
            #     ["latents", "conditions", "audio_latents"] rather than this field. Its reverse
            #     guard below fires only OUTSIDE a2v — the one mode where the field is meaningful —
            #     so a non-default value here loads clean and is silently ignored (#20). Refuse it
            #     in-mode too, mirroring the reference_latents_dir ic_lora rule-6b guard, until
            #     A2VStrategy.get_data_sources() takes the configured name.
            if self.audio.audio_latents_dir != "audio_latents":
                raise ValueError(
                    f"audio.audio_latents_dir is non-default "
                    f"({self.audio.audio_latents_dir!r}) while mode == 'audio_to_video': "
                    "conditioning/a2v.py:118's get_data_sources hardcodes the literal source list "
                    "and never reads this field, so a non-default value would be silently "
                    "ignored — the run would train on whatever audio_latents/ happens to sit on "
                    "the Volume rather than the directory this config declares (lean "
                    "field-split — no silently-ignored config block). Remove it (keep the "
                    "default 'audio_latents'), or land A2VStrategy.get_data_sources() reading the "
                    "configured name first."
                )
        else:
            # (e) REVERSE guard: a non-default audio-block field under any non-a2v mode would be
            #     silently ignored — reject at config load.
            nondefault_audio = [
                name
                for name, default in audio_field_defaults.items()
                if getattr(self.audio, name) != default
            ]
            if nondefault_audio:
                raise ValueError(
                    f"audio field(s) {nondefault_audio} set while conditioning.mode is "
                    f"{self.conditioning.mode!r}: the audio block (is_generated / with_audio / "
                    f"audio_latents_dir / generate_audio) is only valid when "
                    f"mode == 'audio_to_video' (lean field-split — no silently-ignored config "
                    f"block). Remove them or set conditioning.mode: audio_to_video."
                )
        return self
