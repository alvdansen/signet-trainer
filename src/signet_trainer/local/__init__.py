"""Local (off-Modal) training -- **BETA, UNTESTED on real weights**.

This package runs the SAME training machinery the Modal path runs (``train/loop.py``'s
``train_loop`` with ``checkpoints_vol=None`` -- the off-Modal case it was designed for;
``models/loader.py``; ``train/validate_gate.py``; ``offload/block_swap.py``) on a local GPU,
for users who have a workstation card rather than Modal credits.

WARNING: **Read this before trusting it:**

* **No end-to-end run has been performed on real weights.** The mechanics are unit-tested on
  CPU with toy modules; the full 22B path is exactly what the beta label means. Issue reports
  are the point -- file them: https://github.com/alvdansen/signet-trainer/issues
* The staged local-training roadmap (what is supported when, and why) is issue #25.
* Scope, per family -- ``model.family`` picks the runner, so a config that has no local path
  is refused by NAME rather than half-run:

  - **ltx** (``local/runner.py``): conditioning modes ``none`` / ``single_frame`` /
    ``multi_frame``, ``ltx_generation`` 2.3 only. Training; there is no local sample arm.
  - **qwen_edit** (``local/qwen_edit.py``): ``--mode preprocess`` and ``--mode train``, the
    two stages that need one card and no Volume. It runs the SAME bodies the Modal stages run
    (``stages/qwen_edit.py``) with the three mounts replaced by directories and the commits
    replaced by no-ops -- not a second implementation. ``--mode sample`` is refused: the render
    needs two ``QwenEditConfig`` fields that do not exist yet, so it is a declared gap on Modal
    too.
  - **h3**, **wan**: no local path. Refused with a pointer.

  Everything else (``ic_lora`` / ``inpaint`` / ``audio_to_video`` modes; frozen-adapter
  stacking; in-loop sampling) is refused at startup -- a loud refusal beats a silent
  half-configured run.
* The offloader (``blocks_to_swap``) is the enabling knob for <80 GB cards on **ltx**, and its
  long-run adapter QUALITY is an open validation item (OFFL-02) even on the Modal path. On a
  48 GB card expect to need deep swapping; on a 24 GB card the 22B does not fit at all today.
  On **qwen_edit** the two runners take opposite polarity on that one field, and deliberately:
  ``local/runner.py`` WARNS when it is 0 on a small card, ``local/qwen_edit.py`` REFUSES any
  other value -- ``BlockSwapOffloader`` is constructed at three sites in this tree and all
  three are LTX, so on qwen_edit the knob is silently inert on Modal too and there is no
  capability to clamp.

* **Windows.** Paths are composed with ``pathlib`` throughout and the config's own ids are
  joined against ``--weights-root`` / ``--output-root``, so a config written with forward
  slashes works unchanged on a Windows console; the entry point also forces ``errors="replace"``
  on stdout/stderr, because these runners print the same unicode banners the Modal stages do.

This package never imports ``modal`` and never dispatches metered work. It keeps the gate
DISCIPLINE anyway: config -> dry-run shape gate -> plan print -> explicit ``--approve``.
"""

from __future__ import annotations

ISSUES_URL = "https://github.com/alvdansen/signet-trainer/issues"
ROADMAP_ISSUE = "https://github.com/alvdansen/signet-trainer/issues/25"

#: Which module owns the local path for each ``model.family``. STRINGS, not callables, and for the
#: reason ``train/family_hooks.LOOP_HOOKS_BY_FAMILY`` gives for the same shape: importing both
#: runners to build a dispatch dict would drag ``ltx_core`` into a ``qwen_edit`` run's import
#: closure and ``diffusers``/``optimum.quanto`` into an ``ltx`` one -- the BK-01 landmine. The
#: dispatcher resolves the string with ``importlib`` AFTER the config says which family it is, so
#: each run imports exactly one family's backend.
#:
#: A family ABSENT from this table has no local path; ``local/runner.run`` refuses it by name and
#: still reports every other applicable reason alongside.
#: ``--min-free-vram-gib``'s default. A shared-card politeness floor, not a fit prediction: it is
#: compared against ``torch.cuda.mem_get_info()[0]`` (FREE right now, not total) before any load, so
#: a run started while somebody else's render holds the card refuses in the first second instead of
#: OOM-ing an hour in. 40 is chosen against the qwen_edit residency estimate (~30 GiB steady at one
#: control slot) with room for the load transient; it is a flag because only the operator knows
#: whether the card is theirs alone.
DEFAULT_MIN_FREE_VRAM_GIB = 40.0

LOCAL_RUNNERS_BY_FAMILY: dict[str, str] = {
    "ltx": "signet_trainer.local.runner",
    "qwen_edit": "signet_trainer.local.qwen_edit",
}

BETA_BANNER = f"""
==============================================================================================
  !!  LOCAL TRAINING -- BETA / UNTESTED  !!

  This path shares its training loop with the validated Modal path, but NO end-to-end LOCAL
  run on real weights has been performed yet. You are the test. Expect rough edges around
  VRAM fit, weight paths and speed -- and please file EVERYTHING you hit:

      {ISSUES_URL}

  Roadmap + what is deliberately not supported yet: {ROADMAP_ISSUE}
  Local support is being tackled next; tickets filed now directly shape it.
==============================================================================================
"""
