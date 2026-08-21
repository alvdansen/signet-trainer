# feat/native-training-architecture — adversarial review brief

> For Signe's review, per Timothy's directive. 16 commits over main@17d3a4c (#83). NOT pushed —
> the push waits on Timothy's word. Written by Meridian, 2026-08-21.

## What the branch claims

1. **`data.sources` is native.** Every signet-native family consumes the multi-source vocabulary
   end-to-end: per-source preprocess into per-source cache roots, and a train-stage weighted
   mixture (`data/multisource.resolve_train_corpus` → `MixtureSampler` through `train_loop`'s
   `sampler=` seam). `num_repeats` is read as a MIXTURE PROPORTION of the fixed step budget —
   the documented divergence from musubi's epoch reading, stated on the field, in the module
   docs, and in the census print.
2. **Musubi-style bucketing/extraction is a transcribed engine** (`prep/extraction.py`, from
   musubi @8934cfb with per-function cites), parameterized per family law (16px/4k+1 wan,
   32px/8k+1 LTX), consumed by:
   - **LTX** (both generations): windows PRE-CUT to distinct lossless clips + one canonical
     `preprocess_dataset` call per source (`prep/ltx_source_plan` + `prep/ltx_window_cut`) —
     forced by the upstream contract (no per-row frame range; path-derived naming with silent
     duplicate collapse; `notes/LTX_PREPROCESS_CONTRACT.md` is the pinned-SHA transcription).
   - **wan, engine `native`**: a signet-owned encode (`prep/wan_encode.py`) — the first full
     consumer of the extraction engine.
   - **qwen_image**: image-mode sources (per-source area budgets, sidecar captions).
3. **The wan family has a second engine.** `model.wan_engine: musubi|native` (default musubi,
   byte-identical). Native runs signet's loop and READS `lora.*`/`training.*` — the knobs the
   locked musubi transcription deliberately refuses. Step math per the oracle's own metadata
   (`ss_timestep_sampling=sigma`: uniform grid, SHIFT-FREE — `discrete_flow_shift` never acted
   in the proven run). PEFT adapters export in the musubi/ComfyUI key vocabulary.

## What is PROVEN vs DECLARED

| claim | status |
|---|---|
| extraction semantics == musubi @8934cfb | transcribed + 16 trap tests + the oracle run's own batch-line arithmetic reproduced |
| wan target set == the oracle's 400 modules | **bijection PROVEN against the artifact header** (tests/test_wan_export.py) |
| wan step math == the oracle's path | transcribed from measured metadata; **loss-curve reproduction on the Kaboom cache NOT RUN** (metered; Timothy's word) |
| LTX upstream contract | scout transcription at the pinned SHA, file:line cites |
| qwen_image family | VALIDATED on live weights pre-branch (~$1.50 smoke, ckpts + cross-stack render) |
| wan-native / LTX-sources / qwen-sources arms | UNVALIDATED-ON-WEIGHTS, marked in code + configs |

## Where to push hardest (my own doubt list)

1. **`prep/wan_encode.py` heavy internals** — `_decode_window_frames`/`_fit_frames`/
   `_encode_pixels`/`_encode_caption` are tested only via mocks; the av decode loop, PIL fit,
   and diffusers VAE call have never run. The VAE-stats parity assert and the arch gate bound
   the blast radius, but the first live preprocess is the real test.
2. **`cut_window`'s FFV1/PyAV encode** (`prep/ltx_window_cut.py`) — bgr0 pix_fmt choice,
   rate handling on VFR sources, and the abort-on-short-window path: untested against real
   containers.
3. **bf16 autocast + PEFT precision on wan-native** — musubi trains LoRA params fp32 under
   bf16 autocast; PEFT injects adapters in the base dtype here. Documented as a divergence
   risk; the oracle-curve gate is the arbiter. Challenge whether it should be forced fp32
   before that run.
4. **Mixture statistics** — MixtureSampler draws per-step categorical over sources then uniform
   within; check the with-replacement semantics against what an operator expects from
   `num_repeats` (the divergence is documented; the QUESTION is whether the chosen native
   semantics are the right ones — flagged for a joint ruling since W3).
5. **The intra-branch consumption windows** — W3 accepted image sources one commit before W4a
   consumed them at preprocess; fine as a merged whole, but check nothing else ships
   accepted-but-unconsumed at the BRANCH TIP.

## Named open rulings (not defects — decisions deliberately NOT made solo)

- **h3 per-source video encode**: SourceSpec carries no reference-pairing vocabulary
  (`reference_pair_seed`/`references_per_sample`/`environment_ref_last`); the refusal names it.
- **num_repeats semantics** (mixture vs epoch) — documented divergence, joint call.
- **`WAN_MUSUBI_RECIPE.discrete_flow_shift` is a dead knob** under the transcribed argv (the
  sigma path never reads it) — the recipe stays as a faithful transcription; flag for a
  docstring note or issue.
- Metered validations queued on Timothy: wan-native oracle-curve run; first LTX-sources and
  qwen-sources live encodes.

## Mechanics

Baseline: full suite == `notes/BASELINE_FAILED_withledger.txt` (63 environmental/pre-existing
entries) at EVERY commit on the branch. Load-bearing tests mutation-checked with the proof in
the commit message. `.planning/` is the spend ledger — never delete. Specs on disk:
`WAN_NATIVE_SPEC.md`, `LTX_PREPROCESS_CONTRACT.md` (signet-work/notes/).
