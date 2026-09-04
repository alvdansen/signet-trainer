"""The musubi-tuner Wan 2.1 RECIPE and its three subprocess invocations. PURE stdlib.

WHAT THIS IS. ``runners/musubi_toml.py`` translates the signet manifest into musubi's *dataset*
dialect; this module translates it into musubi's *command line*. Both directions are needed because
the runner owns caching end to end: ``wan_cache_latents.py`` and
``wan_cache_text_encoder_outputs.py`` read the dataset TOML directly and ``wan_train_network.py``
reads it a third time (``docs/source-methods/musubi-wan21/train_kohya.py:109,121,140``).

⛔ STDLIB ONLY — NOT MERELY THE PACKAGE CONVENTION, A HARD REQUIREMENT OF THE IMAGE THIS RUNS ON.
Its sibling ``musubi_toml.py`` may import ``config/sources.py`` (and therefore pydantic v2) because
it only ever runs LOCALLY. This module is imported INSIDE the musubi container, where pydantic v2
does not exist and cannot:

    train_kohya.py:37   .pip_install("pydantic==1.10.13", "hf_transfer")
    pyproject.toml      [project.dependencies]  pydantic>=2.10.4

The house recipe pins **pydantic 1.10.13** into the image, AFTER musubi's own
``requirements.txt``, and signet's ``config/load.load_config_from_text`` needs pydantic **v2**. One
interpreter cannot carry both. That single line is why ``modal/fns.wan_train`` is a
THREADED-PARAMETER stage (the ``h3_preprocess`` shape) rather than a ``config_yaml: str`` stage (the
``train`` / ``h3_train`` / ``qwen_edit_train`` shape): it never loads a ``SignetConfig``
in-container, so it never touches pydantic at all. Adding a pydantic import anywhere in this
module's closure breaks the stage inside a metered container, at the first statement, for a reason
that is invisible from a laptop where both versions resolve fine.

[UNVERIFIED] WHY musubi wants pydantic 1.x is not established here — the pin is TRANSCRIBED from the
house recipe, not re-derived, and this pass performs zero downloads. What IS established is that the
two pins are mutually exclusive, which is all the design decision needs.

THE RECIPE IS LOCKED HERE, NOT IN THE CONFIG, and that is the ``QWEN_EDIT_RENDER_RECIPE`` precedent
rather than a shortcut. Every value in :data:`WAN_MUSUBI_RECIPE` is transcribed line-for-line from
``train_kohya.py:129-160`` — the one Wan 2.1 run this project has a working record of. They are
recipe terms in the same sense that ``quantize_qwen_edit``'s qfloat8 is one: settled by the method,
not knobs an operator turns per round. What DOES vary between rounds — the dataset — is exactly what
``runners/musubi_toml.render_from_config`` renders, which is what makes "only the dataset changed
between rounds" a structural property of this stage instead of a discipline.

⚠ ``discrete_flow_shift = 7.0`` is a REAL, REQUIRED parameter of this family and is why this module
carries the ``wan_`` filename prefix: ``tests/test_no_wan_params.py`` was rescoped by FAMILY on
2026-08-09 so that a family-prefixed module may say ``shift`` but may only pin ITS OWN value(s) (7.0 for
``wan_``'s Wan 2.1 recipe and 5.0 for its Wan 2.2 recipe, never Wan's 4.0 in a Qwen sampler,
never a stray default). The prefix is what puts this
file under that stricter value-level rule instead of outside every rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

__all__ = [
    "WAN22_BOUNDARIES",
    "WAN22_COMPONENT_CONFIG_FIELDS",
    "WAN22_EXPERTS",
    "WAN22_MUSUBI_RECIPE",
    "WAN22_TASKS",
    "WAN_CACHE_LATENTS_SCRIPT",
    "WAN_CACHE_TEXT_ENCODER_SCRIPT",
    "WAN_COMPONENT_CONFIG_FIELDS",
    "WAN_MUSUBI_RECIPE",
    "WAN_TRAIN_NETWORK_SCRIPT",
    "Wan22ExpertRecipe",
    "Wan22MusubiRecipe",
    "WanComponents",
    "WanMusubiRecipe",
    "wan22_cache_latents_argv",
    "wan22_cache_text_encoder_argv",
    "wan22_resolve_component_ids",
    "wan22_stage_argv",
    "wan22_train_network_argv",
    "wan_cache_latents_argv",
    "wan_cache_text_encoder_argv",
    "wan_clips_per_media",
    "wan_resolve_component_ids",
    "wan_stage_argv",
    "wan_train_network_argv",
]

# --------------------------------------------------------------------------------------------------
# The three upstream entry points, by NAME. Relative, because every one is invoked with the
# musubi-tuner checkout as CWD (train_kohya.py's image does ``.workdir("musubi-tuner")``).
# --------------------------------------------------------------------------------------------------

WAN_CACHE_LATENTS_SCRIPT = "wan_cache_latents.py"
WAN_CACHE_TEXT_ENCODER_SCRIPT = "wan_cache_text_encoder_outputs.py"
WAN_TRAIN_NETWORK_SCRIPT = "wan_train_network.py"


@dataclass(frozen=True)
class WanMusubiRecipe:
    """The LOCKED Wan 2.1 t2v-14B LoRA recipe, transcribed from ``train_kohya.py:129-160``.

    Frozen and module-level for the same reason ``QWEN_EDIT_RENDER_RECIPE`` is: ONE declaration,
    read by the entrypoint (to print what the run will do) and by the container (to build the argv).
    A value threaded through the dispatch instead would be two numbers that can disagree, and the
    disagreement would be visible only in a log nobody diffs.
    """

    #: ``--task``. t2v-14B is the text-to-video 14B Wan 2.1 task. NOT i2v: train_kohya.py downloads
    #: the T5/CLIP encoders from the I2V repo (they are shared) but trains the T2V DiT.
    task: str = "t2v-14B"
    #: ``--network_module`` / ``--network_dim``. musubi's own Wan LoRA implementation.
    network_module: str = "networks.lora_wan"
    network_dim: int = 32
    #: ``--discrete_flow_shift``. The static flow shift for this family. See the ⚠ note in the module
    #: docstring: 7.0 is Wan 2.1's own value and one of exactly TWO literals
    #: ``tests/test_no_wan_params.py`` admits from a ``wan_``-prefixed module (the other is the
    #: Wan 2.2 recipe's 5.0).
    discrete_flow_shift: float = 7.0
    #: ``--learning_rate`` — a STRING, not a float, because argv is strings and ``str(2e-4)`` is
    #: ``'0.0002'``. Both parse the same; keeping the source spelling keeps a rendered command line
    #: diffable against the transcription it came from.
    learning_rate: str = "2e-4"
    optimizer_type: str = "adamw8bit"
    optimizer_args: str = "weight_decay=0.01"
    #: ``--max_train_epochs``. ⚠ musubi is EPOCH-driven. ``training.max_steps`` in the signet config
    #: is NOT read by the runner — it is signet's accounting basis for the cost line. The two are
    #: printed side by side by ``modal/cost.format_wan_batch_line`` precisely so the difference is
    #: visible rather than assumed away.
    max_train_epochs: int = 16
    save_every_n_epochs: int = 1
    mixed_precision: str = "bf16"
    #: ``--batch_size`` of the TEXT-ENCODER cache pass (train_kohya.py:123). Unrelated to a
    #: dataset's per-source ``batch_size``, which lives in the rendered TOML.
    text_encoder_cache_batch_size: int = 16
    #: ``accelerate launch --num_cpu_threads_per_process``.
    num_cpu_threads_per_process: int = 1


#: THE Wan 2.1 recipe. One instance, read from both sides of the dispatch.
WAN_MUSUBI_RECIPE = WanMusubiRecipe()


# --------------------------------------------------------------------------------------------------
# Wan 2.2 A14B (mixture of two experts) — the SECOND locked recipe, transcribed from lora-gym
# ``templates/modal/train_wan22_i2v.py`` (copied to ``docs/source-methods/lora-gym-wan22/``,
# ORACLE_COMMIT.txt beside it) exactly as ``WanMusubiRecipe`` was transcribed from train_kohya.py.
#
# The Wan 2.2 method trains ONE LoRA PER EXPERT: the same musubi entry points, the same dataset
# TOML, but ``--dit`` names one expert's checkpoint and ``--min_timestep/--max_timestep`` restrict
# training to that expert's side of the hand-off boundary. A concept is therefore two runs
# (``wan_expert: high`` then ``wan_expert: low``) producing two adapters, loaded one per expert at
# inference. There is NO open-CLIP branch in Wan 2.2 A14B, so ``WanComponents.clip`` is ``None``
# and the cache pass carries no ``--clip``.
# --------------------------------------------------------------------------------------------------

#: ``--task`` per training mode. The SAME expert checkpoint is trained under either; what differs
#: is the conditioning the latent cache writes (``--i2v``, lora-gym:397) and the boundary below.
WAN22_TASKS: dict[str, str] = {"t2v": "t2v-A14B", "i2v": "i2v-A14B"}

#: The timestep at which Wan 2.2 hands off from the high-noise expert to the low-noise expert, per
#: task. lora-gym:404 — "I2V boundary: 900"; its T2V sibling template uses 875. The HIGH expert
#: trains on ``[boundary, 1000]``, the LOW expert on ``[0, boundary]``.
WAN22_BOUNDARIES: dict[str, int] = {"t2v": 875, "i2v": 900}

#: The two experts, by the names lora-gym and the Comfy-Org checkpoints both use.
WAN22_EXPERTS: tuple[str, ...] = ("high", "low")


@dataclass(frozen=True)
class Wan22ExpertRecipe:
    """One expert's hyperparameters — lora-gym ``EXPERT_CONFIG[<expert>]`` (lines 70-85).

    STRINGS, not numbers, for the reason ``WanMusubiRecipe.learning_rate`` is a string: argv are
    strings and keeping the source spelling keeps a rendered command line diffable against the
    transcription it came from (``str(1e-4)`` is ``'0.0001'``; the oracle writes ``"1e-4"``).
    """

    learning_rate: str
    network_dim: str
    network_alpha: str
    max_train_epochs: str
    save_every_n_epochs: str


@dataclass(frozen=True)
class Wan22MusubiRecipe:
    """The LOCKED Wan 2.2 A14B two-expert LoRA recipe, transcribed from lora-gym lines 60-85 and
    397-421. Frozen and module-level for the reason ``WanMusubiRecipe`` is: ONE declaration read
    by the entrypoint (to print what the run will do) and by the container (to build the argv).

    ⚠ ``discrete_flow_shift`` is ``"5.0"`` here where the 2.1 recipe pins ``7.0`` — lora-gym's
    "I2V standard" (line 68). ``tests/test_no_wan_params.py`` admits exactly the set ``{7.0, 5.0}``
    from ``wan_``-prefixed modules, one value per recipe; any third literal is a surprise.
    """

    network_module: str = "networks.lora_wan"
    discrete_flow_shift: str = "5.0"
    timestep_sampling: str = "shift"
    #: ``--preserve_distribution_shape`` — keeps musubi's timestep distribution shaped as it would
    #: be over the full range even though ``--min/--max_timestep`` clip it to one expert's window.
    preserve_distribution_shape: bool = True
    optimizer_type: str = "adamw8bit"
    optimizer_args: str = "weight_decay=0.01"
    lr_scheduler: str = "polynomial"
    lr_scheduler_power: str = "2"
    lr_scheduler_min_lr_ratio: str = "0.01"
    #: fp16 in BOTH positions (``accelerate launch`` and the script), as the oracle has it and as
    #: the 2.1 recipe's bf16 note explains: dropping either changes what runs.
    mixed_precision: str = "fp16"
    text_encoder_cache_batch_size: int = 16
    num_cpu_threads_per_process: int = 1
    max_data_loader_n_workers: int = 2
    high: Wan22ExpertRecipe = Wan22ExpertRecipe(
        learning_rate="1e-4", network_dim="8", network_alpha="8",
        max_train_epochs="50", save_every_n_epochs="5",
    )
    low: Wan22ExpertRecipe = Wan22ExpertRecipe(
        learning_rate="8e-5", network_dim="42", network_alpha="42",
        max_train_epochs="50", save_every_n_epochs="5",
    )

    def task(self, mode: str) -> str:
        """``--task`` for ``mode`` (``t2v`` / ``i2v``); an unknown mode is refused, never guessed."""
        if mode not in WAN22_TASKS:
            raise ValueError(
                f"Wan22MusubiRecipe.task: unknown task mode {mode!r}; legal: {sorted(WAN22_TASKS)}"
            )
        return WAN22_TASKS[mode]

    def boundary(self, mode: str) -> int:
        """The expert hand-off timestep for ``mode``."""
        if mode not in WAN22_BOUNDARIES:
            raise ValueError(
                f"Wan22MusubiRecipe.boundary: unknown task mode {mode!r}; legal: "
                f"{sorted(WAN22_BOUNDARIES)}"
            )
        return WAN22_BOUNDARIES[mode]

    def window(self, mode: str, expert: str) -> tuple[int, int]:
        """``(min_timestep, max_timestep)`` for ``expert`` under ``mode`` (lora-gym:405)."""
        boundary = self.boundary(mode)
        if expert == "high":
            return (boundary, 1000)
        if expert == "low":
            return (0, boundary)
        raise ValueError(
            f"Wan22MusubiRecipe.window: unknown expert {expert!r}; legal: {list(WAN22_EXPERTS)}"
        )

    def expert(self, name: str) -> Wan22ExpertRecipe:
        """The per-expert hyperparameters for ``name``."""
        if name == "high":
            return self.high
        if name == "low":
            return self.low
        raise ValueError(
            f"Wan22MusubiRecipe.expert: unknown expert {name!r}; legal: {list(WAN22_EXPERTS)}"
        )


#: THE Wan 2.2 recipe. One instance, read from both sides of the dispatch.
WAN22_MUSUBI_RECIPE = Wan22MusubiRecipe()


@dataclass(frozen=True)
class WanComponents:
    """The Wan weight components, as ids RELATIVE to the weights Volume mount.

    Four under Wan 2.1; THREE under Wan 2.2 A14B, whose experts have no open-CLIP branch —
    ``clip`` is ``None`` there and no argv builder for that generation reads it.

    Ids, never absolute paths: the mount point is a CONTAINER fact (``modal/app.WEIGHTS_DIR``) and
    the ids are a CONFIG fact, so the container composes ``WEIGHTS_DIR / id`` and the local side
    never has to know where the Volume lands. Same split ``h3_preprocess`` uses for its four
    component ids.

    ⚠ These are the four files ``train_kohya.py:69-92`` obtains by ``hf_hub_download`` from two
    HARDCODED Hub repo ids at run time. signet does not do that: weights are resolved from the
    weights Volume so a run is reproducible, air-gappable and not silently re-downloading 30+ GiB
    per container. That difference is the whole reason :func:`wan_resolve_component_ids` exists.
    """

    dit: str
    vae: str
    t5: str
    clip: str | None


#: Which ``model:`` field carries each component, named ONCE so the entrypoint's gap check and the
#: resolver below cannot drift apart. ``clip`` maps to a field that DOES NOT EXIST on ``ModelConfig``
#: yet — that is the point, and :func:`wan_resolve_component_ids` refuses on it by name.
WAN_COMPONENT_CONFIG_FIELDS: dict[str, str] = {
    "dit": "model_id",
    "vae": "vae_id",
    "t5": "text_encoder_id",
    "clip": "clip_id",
}


def wan_resolve_component_ids(
    model_cfg: object, *, schema_defaults: Mapping[str, object] | None = None
) -> WanComponents:
    """Read the four component ids off a ``model:`` block. Refuses, naming each gap.

    As of 2026-08-10 every one of the four is DECLARABLE — ``clip_id`` landed on ``ModelConfig`` and
    ``vae_id``'s family fence gained ``"wan"`` — so this resolves cleanly on a config that names
    them. It still refuses on the shipped example, and correctly: no Wan components are on the
    weights Volume and no ``download_wan_weights`` stage writes them, so there is no honest value to
    put in that config yet. The refusal below is the thing standing between that and a metered
    container full of the wrong weights.

    ``model_cfg`` is typed ``object`` and read by ``getattr`` with a default rather than annotated
    ``ModelConfig``, the ``_qwen_edit_render_request`` idiom: this module must stay importable on an
    interpreter that has no pydantic (see the module docstring), and the fields it wants do not all
    exist yet. The day they land, every caller starts seeing real values and nothing here changes.

    ⛔⛔ ``schema_defaults`` IS NOT OPTIONAL POLISH — IT CLOSES A SILENT WRONG-WEIGHTS HOLE. Two of
    the four fields are shared with the LTX family and carry LTX DEFAULTS, not ``None``:
    ``ModelConfig.text_encoder_id`` defaults to ``"gemma-3-12b-it"`` and ``model_id`` to the LTX
    checkpoint. A truthiness test alone therefore RESOLVES on a wan config that declared neither,
    and the stage would hand musubi ``--t5 /weights/gemma-3-12b-it`` — a Gemma directory where it
    expects a umT5 ``.pth``. That fails, expensively and confusingly, after the latent cache pass
    has already run; and the failure reads as a musubi bug rather than as a config that never named
    a text encoder. Passing ``{field: ModelConfig.model_fields[field].default}`` lets this refuse an
    INHERITED value as sharply as a missing one, and DERIVING those defaults from the schema (rather
    than restating them here) is what keeps the check true when a default changes. Omitting the
    argument keeps the older, weaker behaviour and is why the parameter is keyword-only and
    documented rather than silently defaulted away.

    FOUR GAPS OF THREE DIFFERENT KINDS, reported together rather than as one blanket "weights are
    not wired", because each needs a different edit:

      * ``model.model_id`` / ``model.text_encoder_id`` — fields that EXIST and are shared with LTX,
        so on a wan config they are INHERITED rather than unset. Declaring them is a config edit.
      * ``model.vae_id`` / ``model.clip_id`` — both exist and are fenced to this family in
        ``config/schema._FAMILY_ONLY_MODEL_IDS``. ``clip_id`` was added because Wan 2.1 needs an
        open-CLIP XLM-RoBERTa-Large ViT-H/14 encoder ALONGSIDE the umT5 one
        (``train_kohya.py:78-82,139``) and no signet family had ever carried two text-side encoders.

    ⚠ THIS LIST USED TO SAY ``clip_id`` "does NOT EXIST AT ALL" and that ``vae_id`` was fenced away
    from ``wan`` — and it said so in the same commit that landed both. An operator reading the
    refusal went to make two edits already made. The remedy text is the whole value of a $0 gate, so
    it is maintained here rather than allowed to describe the tree it was written against.

    THE REMAINING GAP IS WEIGHTS, NOT SCHEMA. ``modal/fns.download_wan_weights`` stages the four
    components (transcribed repo ids and filenames, ``train_kohya.py:69-92``) into the weights
    Volume and prints the four id strings to paste into ``model:``.

    ⛔ NOTHING IS GUESSED HERE. Composing the CLIP path from ``text_encoder_id`` is the one tempting
    shortcut and it is wrong in the way that costs money: musubi would load a umT5 checkpoint where
    it expects open-CLIP, inside a metered container, after the dataset cache pass has already run.

    Raises:
        NotImplementedError: until all four ids resolve to DECLARED values. The message separates
            the inherited ones from the absent ones and names what lands each.
    """
    defaults: Mapping[str, object] = schema_defaults or {}
    resolved: dict[str, str] = {}
    absent: list[str] = []
    inherited: list[str] = []
    for component, field in WAN_COMPONENT_CONFIG_FIELDS.items():
        value = getattr(model_cfg, field, None)
        if not value:
            absent.append(f"{component} (model.{field})")
        elif field in defaults and value == defaults[field]:
            inherited.append(f"{component} (model.{field} is still its schema default {value!r})")
        else:
            resolved[component] = str(value)
    if not absent and not inherited:
        return WanComponents(**resolved)
    raise NotImplementedError(
        "wan_resolve_component_ids: the Wan 2.1 weight components are not resolvable from this "
        f"model: block — {len(absent)} absent {absent}, {len(inherited)} INHERITED FROM THE LTX "
        f"DEFAULT {inherited}. An inherited value is refused as firmly as a missing one: "
        "model.text_encoder_id defaults to LTX's Gemma encoder, so accepting it would hand musubi "
        "--t5 <weights>/gemma-3-12b-it where it expects a umT5 checkpoint, after the latent cache "
        "pass has already run. train_kohya.py:69-92 obtains all four components by hf_hub_download "
        "from two HARDCODED Hub repo ids at run time; signet stages them into the weights Volume "
        "instead, so each needs a DECLARED config field. "
        "ALL FOUR IDS ARE DECLARABLE — model_id / vae_id / text_encoder_id / clip_id all exist on "
        "ModelConfig, and vae_id and clip_id are fenced to this family. (An earlier version of this "
        "message told the operator to add the clip_id field and widen the vae_id fence; the commit "
        "that wrote the message had already done both. Time spent proving a refusal wrong is what a "
        "message costs when it outlives its tree.) "
        "WHAT LANDS IT: run modal/fns.download_wan_weights to stage the four components, then "
        "declare the paths it prints — model_id: wan2.1/wan2.1_t2v_14B_bf16.safetensors, "
        "vae_id: wan2.1/wan_2.1_vae.safetensors, "
        "text_encoder_id: wan2.1/models_t5_umt5-xxl-enc-bf16.pth, "
        "clip_id: wan2.1/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth. "
        "⛔ Do NOT compose the CLIP path from text_encoder_id: musubi would load umT5 where it "
        "expects open-CLIP, in a metered container, after the cache pass has already run."
    )


# --------------------------------------------------------------------------------------------------
# The three subprocess invocations — transcribed, then parameterised only where signet differs
# --------------------------------------------------------------------------------------------------


def wan_cache_latents_argv(*, dataset_config: str, vae: str, clip: str) -> list[str]:
    """Stage 1 of 3 — ``wan_cache_latents.py`` (``train_kohya.py:105-114``), verbatim.

    ``--vae_cache_cpu`` is carried because the transcription carries it: it keeps the VAE's cache on
    CPU RAM rather than VRAM, which is what makes the 14B pass fit beside the encoder.
    """
    return [
        "python",
        WAN_CACHE_LATENTS_SCRIPT,
        "--dataset_config", dataset_config,
        "--vae", vae,
        "--clip", clip,
        "--vae_cache_cpu",
    ]


def wan_cache_text_encoder_argv(
    *, dataset_config: str, t5: str, recipe: WanMusubiRecipe = WAN_MUSUBI_RECIPE
) -> list[str]:
    """Stage 2 of 3 — ``wan_cache_text_encoder_outputs.py`` (``train_kohya.py:116-126``), verbatim.

    ⚠ The caption granularity trap lives HERE, not in this argv. This pass caches ONE text embedding
    per CAPTION FILE, while the latent cache above is per CLIP — so a caption naming a moment
    ("reaching toward each other") is false for a ``uniform`` window starting at frame 75. That is
    what ``SourceSpec.caption_extension``'s per-source override exists for; nothing in this command
    line can detect it.
    """
    return [
        "python",
        WAN_CACHE_TEXT_ENCODER_SCRIPT,
        "--dataset_config", dataset_config,
        "--t5", t5,
        "--batch_size", str(recipe.text_encoder_cache_batch_size),
        "--fp8_t5",
    ]


def wan_train_network_argv(
    *,
    dataset_config: str,
    components: WanComponents,
    output_dir: str,
    output_name: str,
    seed: int,
    recipe: WanMusubiRecipe = WAN_MUSUBI_RECIPE,
) -> list[str]:
    """Stage 3 of 3 — ``accelerate launch wan_train_network.py`` (``train_kohya.py:128-161``).

    Transcribed flag for flag. Only five values are parameterised, and each for a stated reason:
    the four component paths and the dataset TOML (signet resolves them from Volumes rather than
    from a Hub download), the output directory and name (signet keys them on ``cfg.output_dir``, so
    a round's artifacts land where every other family's do), and the seed (``cfg.seed`` —
    D-NOHARDCODE; the transcription's literal 42 is the shipped config's value anyway, so this
    changes nothing about the reference run and makes a second one expressible).

    ⚠ ``--mixed_precision bf16`` appears TWICE and that is not a transcription slip: the first is
    ``accelerate launch``'s, the second is the training script's own. Dropping either changes what
    runs.
    """
    return [
        "accelerate", "launch",
        "--num_cpu_threads_per_process", str(recipe.num_cpu_threads_per_process),
        "--mixed_precision", recipe.mixed_precision,
        WAN_TRAIN_NETWORK_SCRIPT,
        "--task", recipe.task,
        "--dit", components.dit,
        "--vae", components.vae,
        "--t5", components.t5,
        "--clip", components.clip,
        "--dataset_config", dataset_config,
        "--sdpa",
        "--mixed_precision", recipe.mixed_precision,
        "--fp8_base",
        "--fp8_scaled",
        "--vae_cache_cpu",
        "--optimizer_type", recipe.optimizer_type,
        "--optimizer_args", recipe.optimizer_args,
        "--learning_rate", recipe.learning_rate,
        "--gradient_checkpointing",
        "--max_data_loader_n_workers", "2",
        "--persistent_data_loader_workers",
        "--network_module", recipe.network_module,
        "--network_dim", str(recipe.network_dim),
        "--discrete_flow_shift", str(recipe.discrete_flow_shift),
        "--max_train_epochs", str(recipe.max_train_epochs),
        "--save_every_n_epochs", str(recipe.save_every_n_epochs),
        "--seed", str(seed),
        "--output_dir", output_dir,
        "--output_name", output_name,
    ]


def wan_stage_argv(
    *,
    dataset_config: str,
    components: WanComponents,
    output_dir: str,
    output_name: str,
    seed: int,
    recipe: WanMusubiRecipe = WAN_MUSUBI_RECIPE,
) -> tuple[tuple[str, list[str]], ...]:
    """The three stages, IN ORDER, as ``(label, argv)`` pairs.

    Returned as one ordered structure rather than three separate calls so the Modal stage can
    iterate and COUNT — a pass that is skipped then prints a zero instead of printing nothing, which
    is the difference between an auditable log and a log that looks fine because a line is absent.
    The ORDER is load-bearing: ``wan_train_network.py`` reads the caches the two passes above
    write, and musubi does not build them on demand.
    """
    return (
        (
            "cache_latents",
            wan_cache_latents_argv(
                dataset_config=dataset_config, vae=components.vae, clip=components.clip
            ),
        ),
        (
            "cache_text_encoder_outputs",
            wan_cache_text_encoder_argv(
                dataset_config=dataset_config, t5=components.t5, recipe=recipe
            ),
        ),
        (
            "train_network",
            wan_train_network_argv(
                dataset_config=dataset_config,
                components=components,
                output_dir=output_dir,
                output_name=output_name,
                seed=seed,
                recipe=recipe,
            ),
        ),
    )


# --------------------------------------------------------------------------------------------------
# Wan 2.2 — the three subprocess invocations, transcribed from lora-gym:396-421
# --------------------------------------------------------------------------------------------------

#: Which ``model:`` field carries each Wan 2.2 component. THREE, not four: Wan 2.2 A14B has no
#: open-CLIP branch, so ``clip_id`` is not merely absent from this table — a SET ``clip_id`` is
#: refused by :func:`wan22_resolve_component_ids`, mirroring how the 2.1 resolver refuses its absence.
WAN22_COMPONENT_CONFIG_FIELDS: dict[str, str] = {
    "dit": "model_id",
    "vae": "vae_id",
    "t5": "text_encoder_id",
}


def wan22_resolve_component_ids(
    model_cfg: object, *, schema_defaults: Mapping[str, object] | None = None
) -> WanComponents:
    """Read the three Wan 2.2 component ids off a ``model:`` block; ``clip`` is ``None``.

    Same contract as :func:`wan_resolve_component_ids` (``getattr`` with a default, so the module
    stays pydantic-free; ``schema_defaults`` closes the inherited-LTX-default hole — see that
    function's docstring, every word of which applies here), with two differences that ARE the
    Wan 2.2 method:

      * ``model.model_id`` names ONE EXPERT's DiT (``wan2.2_i2v_high_noise_14B_fp16.safetensors``
        or ``..._low_...``). Which expert is a separate declared fact (``model.wan_expert``), checked
        against the filename by the entrypoint's gap check — this resolver only reads ids;
      * ``model.clip_id`` must be UNSET. lora-gym's cache pass (line 397) carries no ``--clip`` and
        the A14B checkpoints have no encoder for it to feed; a set value here would be a config
        asserting a component no part of the run reads (lean field-split), so it is refused by name.

    Raises:
        NotImplementedError: until all three ids resolve to DECLARED values and ``clip_id`` is unset.
    """
    defaults: Mapping[str, object] = schema_defaults or {}
    resolved: dict[str, str] = {}
    absent: list[str] = []
    inherited: list[str] = []
    for component, field_name in WAN22_COMPONENT_CONFIG_FIELDS.items():
        value = getattr(model_cfg, field_name, None)
        if not value:
            absent.append(f"{component} (model.{field_name})")
        elif field_name in defaults and value == defaults[field_name]:
            inherited.append(
                f"{component} (model.{field_name} is still its schema default {value!r})"
            )
        else:
            resolved[component] = str(value)
    clip = getattr(model_cfg, "clip_id", None)
    if not absent and not inherited and not clip:
        return WanComponents(clip=None, **resolved)
    problems: list[str] = []
    if absent or inherited:
        problems.append(
            f"{len(absent)} absent {absent}, {len(inherited)} INHERITED FROM THE LTX DEFAULT "
            f"{inherited} (an inherited value is refused as firmly as a missing one: "
            f"model.text_encoder_id defaults to LTX's Gemma encoder and musubi expects a umT5 .pth)"
        )
    if clip:
        problems.append(
            f"model.clip_id is SET ({clip!r}) but Wan 2.2 A14B has no open-CLIP branch: neither "
            f"wan_cache_latents.py nor wan_train_network.py receives --clip under generation 2.2 "
            f"(lora-gym train_wan22_i2v.py:397,405-421), so the value would describe a component no "
            f"part of the run reads. Remove clip_id"
        )
    raise NotImplementedError(
        "wan22_resolve_component_ids: the Wan 2.2 weight components are not resolvable from this "
        "model: block — " + "; ".join(problems) + ". "
        "WHAT LANDS IT: run modal/fns.download_wan22_weights (task i2v or t2v) to stage the two "
        "experts + VAE + umT5 into the weights Volume, then declare the paths it prints — "
        "model_id: wan2.2/wan2.2_i2v_high_noise_14B_fp16.safetensors (or _low_ for wan_expert: "
        "low), vae_id: wan2.2/wan_2.1_vae.safetensors, "
        "text_encoder_id: wan2.2/models_t5_umt5-xxl-enc-bf16.pth — and NO clip_id."
    )


def wan22_cache_latents_argv(*, dataset_config: str, vae: str, i2v: bool) -> list[str]:
    """Stage 1 of 3 — ``wan_cache_latents.py`` (lora-gym:396-397), verbatim.

    No ``--clip``: the A14B family has no open-CLIP branch. ``--i2v`` when the task is i2v — it
    makes the cache pass write the first-frame conditioning latents the I2V DiT trains against;
    without it an i2v-A14B run trains on caches shaped for t2v.
    """
    argv = [
        "python",
        WAN_CACHE_LATENTS_SCRIPT,
        "--dataset_config", dataset_config,
        "--vae", vae,
        "--vae_cache_cpu",
    ]
    if i2v:
        argv.append("--i2v")
    return argv


def wan22_cache_text_encoder_argv(
    *, dataset_config: str, t5: str, recipe: Wan22MusubiRecipe = WAN22_MUSUBI_RECIPE
) -> list[str]:
    """Stage 2 of 3 — ``wan_cache_text_encoder_outputs.py`` (lora-gym:400-401), verbatim.

    Identical in shape to the 2.1 pass (umT5 is shared across the generations); a separate
    function so the 2.2 path reads only its own recipe. The caption-granularity trap documented on
    :func:`wan_cache_text_encoder_argv` applies unchanged.
    """
    return [
        "python",
        WAN_CACHE_TEXT_ENCODER_SCRIPT,
        "--dataset_config", dataset_config,
        "--t5", t5,
        "--batch_size", str(recipe.text_encoder_cache_batch_size),
        "--fp8_t5",
    ]


def wan22_train_network_argv(
    *,
    dataset_config: str,
    components: WanComponents,
    task_mode: str,
    expert: str,
    output_dir: str,
    output_name: str,
    seed: int,
    blocks_to_swap: int = 0,
    recipe: Wan22MusubiRecipe = WAN22_MUSUBI_RECIPE,
) -> list[str]:
    """Stage 3 of 3 — ``accelerate launch wan_train_network.py`` (lora-gym:405-421).

    Transcribed flag for flag, in the oracle's order. Parameterised only where signet differs, each
    for a stated reason: the three component paths and the dataset TOML (resolved from Volumes);
    ``task_mode``/``expert`` (the oracle fixes i2v and takes the expert from its CLI — here both
    are declared config fields, ``model.wan_task`` / ``model.wan_expert``); output dir/name (keyed
    on ``cfg.output_dir``); the seed (``cfg.seed``; the oracle's literal ``"42"``).

    ONE ADDITION, appended AFTER the transcription so the oracle's span stays contiguous and
    diffable: ``--blocks_to_swap N`` when ``N > 0``. This is musubi's OWN offloader — the reference
    implementation flimmer's hook-based one never validated against — driven by
    ``offload.blocks_to_swap``, which is inert everywhere else in signet. ``0`` emits nothing, so a
    default config renders the oracle's argv exactly.

    ⛔ NOT TRANSCRIBED, ON PURPOSE: the oracle's ``--network_weights`` warm start. lora-gym globs
    the newest ``*.safetensors`` in ``/outputs/resume_checkpoints/`` and resumes from it
    unconditionally (train_wan22_i2v.py:322-328, 423-424). On the shared volume that file was a
    rank-42 adapter from another concept (2026-09-04): the rank-8 HIGH run died on a state_dict
    size mismatch and the rank-42 LOW run loaded it silently. A warm start is a declared config
    input or nothing; this argv never carries one.

    ``--mixed_precision fp16`` appears twice (launcher + script), as in the 2.1 recipe.
    ``--log_with tensorboard --logging_dir <out>/logs`` is carried because the oracle carries it;
    ``tensorboard`` is in musubi's DEV dependency group, not its runtime deps, so the musubi image
    installs it explicitly (modal/app.py).
    """
    per_expert = recipe.expert(expert)
    min_ts, max_ts = recipe.window(task_mode, expert)
    argv = [
        "accelerate", "launch",
        "--num_cpu_threads_per_process", str(recipe.num_cpu_threads_per_process),
        "--mixed_precision", recipe.mixed_precision,
        WAN_TRAIN_NETWORK_SCRIPT,
        "--task", recipe.task(task_mode),
        "--dit", components.dit,
        "--vae", components.vae,
        "--t5", components.t5,
        "--dataset_config", dataset_config,
        "--sdpa",
        "--mixed_precision", recipe.mixed_precision,
        "--fp8_base",
        "--fp8_scaled",
        "--vae_cache_cpu",
        "--min_timestep", str(min_ts),
        "--max_timestep", str(max_ts),
    ]
    if recipe.preserve_distribution_shape:
        argv.append("--preserve_distribution_shape")
    argv += [
        "--optimizer_type", recipe.optimizer_type,
        "--optimizer_args", recipe.optimizer_args,
        "--learning_rate", per_expert.learning_rate,
        "--lr_scheduler", recipe.lr_scheduler,
        "--lr_scheduler_min_lr_ratio", recipe.lr_scheduler_min_lr_ratio,
        "--lr_scheduler_power", recipe.lr_scheduler_power,
        "--gradient_checkpointing",
        "--max_data_loader_n_workers", str(recipe.max_data_loader_n_workers),
        "--persistent_data_loader_workers",
        "--network_module", recipe.network_module,
        "--network_dim", per_expert.network_dim,
        "--network_alpha", per_expert.network_alpha,
        "--timestep_sampling", recipe.timestep_sampling,
        "--discrete_flow_shift", recipe.discrete_flow_shift,
        "--max_train_epochs", per_expert.max_train_epochs,
        "--save_every_n_epochs", per_expert.save_every_n_epochs,
        "--seed", str(seed),
        "--output_dir", output_dir,
        "--output_name", output_name,
        "--log_with", "tensorboard",
        "--logging_dir", f"{output_dir}/logs",
    ]
    if blocks_to_swap > 0:
        argv += ["--blocks_to_swap", str(blocks_to_swap)]
    return argv


def wan22_stage_argv(
    *,
    dataset_config: str,
    components: WanComponents,
    task_mode: str,
    expert: str,
    output_dir: str,
    output_name: str,
    seed: int,
    blocks_to_swap: int = 0,
    recipe: Wan22MusubiRecipe = WAN22_MUSUBI_RECIPE,
) -> tuple[tuple[str, list[str]], ...]:
    """The three Wan 2.2 stages, IN ORDER, as ``(label, argv)`` pairs — the ``wan_stage_argv``
    contract (same labels, same count, same order) so the Modal stage iterates either generation
    through one loop and one set of commit points.
    """
    return (
        (
            "cache_latents",
            wan22_cache_latents_argv(
                dataset_config=dataset_config, vae=components.vae, i2v=(task_mode == "i2v")
            ),
        ),
        (
            "cache_text_encoder_outputs",
            wan22_cache_text_encoder_argv(
                dataset_config=dataset_config, t5=components.t5, recipe=recipe
            ),
        ),
        (
            "train_network",
            wan22_train_network_argv(
                dataset_config=dataset_config,
                components=components,
                task_mode=task_mode,
                expert=expert,
                output_dir=output_dir,
                output_name=output_name,
                seed=seed,
                blocks_to_swap=blocks_to_swap,
                recipe=recipe,
            ),
        ),
    )


# --------------------------------------------------------------------------------------------------
# Clip arithmetic — how much WORK one media file contributes, per source
# --------------------------------------------------------------------------------------------------


def wan_clips_per_media(
    extraction: str, target_frames: Sequence[int], frame_sample: int
) -> int | None:
    """How many clips ONE media file yields under ``extraction``; ``None`` when it is not knowable.

    Derived from ``ExtractionMode``'s own transcription of the upstream ``if/elif`` chain
    (``config/sources.py``). Takes plain values rather than a ``SourceSpec`` so this module keeps
    its stdlib-only, pydantic-free closure (see the module docstring).

    ``None`` IS THE HONEST ANSWER for two of the six modes, and returning it rather than a guess is
    the point:

      * ``chunk`` tiles the whole video and DROPS the remainder — the count is
        ``len(video) // target``, and the video length is on a Volume this process cannot read
        (Pitfall 1: no filesystem touch during validation).
      * ``slide`` walks windows at ``0, stride, 2*stride, ...`` until the video runs out — same
        dependency.

    The other four are arithmetic: ``head`` yields one clip per declared length, ``uniform`` yields
    ``frame_sample`` windows per declared length, ``full`` is one clip by definition, and an image
    contributes itself.
    """
    if extraction == "image":
        return 1
    if extraction == "full":
        return 1
    if extraction == "head":
        return len(target_frames)
    if extraction == "uniform":
        return frame_sample * len(target_frames)
    if extraction in ("chunk", "slide"):
        return None
    raise ValueError(
        f"wan_clips_per_media: unknown extraction {extraction!r}. The vocabulary is "
        f"ExtractionMode's (config/sources.py) and has exactly six members; a seventh name here "
        f"would be priced as something musubi's schema validator rejects."
    )
