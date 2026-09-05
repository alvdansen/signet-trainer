"""
Wan 2.2 I2V A14B LoRA Training (with optional merge)
=====================================================
Trains against the base DiT weights. Optionally merges an accelerator LoRA
(Lightning, etc.) into the DiT before training via the MERGE_PRESET config.

Usage:
  1. Upload dataset:  python -m modal run train_wan22_i2v.py::add_to_volume_datasets
  2. Train high:      python -m modal run train_wan22_i2v.py::run_high
  3. Train low:       python -m modal run train_wan22_i2v.py::run_low

  With merge (set MERGE_PRESET in CONFIG section, or use the merged entrypoints):
  4. Train high+merge: python -m modal run train_wan22_i2v.py::run_high_merged
  5. Train low+merge:  python -m modal run train_wan22_i2v.py::run_low_merged

At inference: load your character LoRA in ComfyUI (+ the accelerator LoRA
if you merged one during training).
"""

import os
import datetime
from pathlib import Path

from modal import App, Image, Secret, Volume

# =============================================================================
# ██████  CONFIG  ██████
# =============================================================================

OUTPUT_NAME = "annika-wan22-i2v"

# --- Merge Presets ---
# Set MERGE_PRESET to a preset name (e.g., "lightning") or a HuggingFace path
# to merge an accelerator LoRA into the DiT before training.
# Set to None for stock (no merge) training.
MERGE_PRESET   = None   # Set to "lightning", "lightning-v1.1", or None
MERGE_STRENGTH = 1.0

MERGE_PRESETS = {
    "lightning": {
        "repo_id": "lightx2v/Wan2.2-Lightning",
        "t2v": {
            "high": "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1/high_noise_model.safetensors",
            "low":  "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1/low_noise_model.safetensors",
        },
        "i2v": {
            "high": "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/high_noise_model.safetensors",
            "low":  "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/low_noise_model.safetensors",
        },
    },
    "lightning-v1.1": {
        "repo_id": "lightx2v/Wan2.2-Lightning",
        "t2v": {
            "high": "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1/high_noise_model.safetensors",
            "low":  "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1/low_noise_model.safetensors",
        },
        # No I2V for V1.1 yet
    },
}
SCRIPT_TASK = "i2v"

# --- Shared Hyperparameters ---
LR_SCHEDULER        = "polynomial"
LR_SCHEDULER_POWER  = "2"
MIN_LR_RATIO        = "0.01"
OPTIMIZER           = "adamw8bit"
SEED                = "42"
DISCRETE_FLOW_SHIFT = "5.0"      # I2V standard

EXPERT_CONFIG = {
    "high": {
        "learning_rate": "1e-4",
        "network_dim":   "8",
        "network_alpha": "8",
        "max_epochs":    "50",
        "save_every":    "5",
    },
    "low": {
        "learning_rate": "8e-5",
        "network_dim":   "42",
        "network_alpha": "42",
        "max_epochs":    "50",
        "save_every":    "5",
    },
}

# =============================================================================
# Modal setup
# =============================================================================

app = App(name="wan22-i2v")
dataset_volume = Volume.from_name("datasets", create_if_missing=True)


@app.local_entrypoint()
def add_to_volume_datasets():
    import pathlib
    script_dir = pathlib.Path(__file__).parent.resolve()
    datasets_path = script_dir / "datasets"
    if not datasets_path.is_dir():
        print(f"ERROR: datasets folder not found at {datasets_path}")
        return "Failed"
    with dataset_volume.batch_upload(force=True) as batch:
        batch.put_directory(str(datasets_path), "/datasets")
    return "Success"


@app.local_entrypoint()
def upload_resume_checkpoint(checkpoint: str):
    import pathlib
    ckpt_path = pathlib.Path(checkpoint).resolve()
    if not ckpt_path.exists():
        print(f"ERROR: File not found: {ckpt_path}")
        return "Failed"
    dest = f"/resume_checkpoints/{ckpt_path.name}"
    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(ckpt_path), dest)
    print(f"Uploaded to kohya-volume:{dest}")
    return "Success"


image = (
    Image.debian_slim(python_version="3.10")
    .env({"HF_HUB_CACHE": "/cache/cache/"})
    .apt_install("git", "ffmpeg", "python3-opencv")
    .pip_install("transformers>=4.46.0", "huggingface_hub")
    .run_commands("git clone https://github.com/kohya-ss/musubi-tuner.git")
    .workdir("musubi-tuner")
    .run_commands(
        "pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu124",
        "pip3 install -r requirements.txt || pip3 install -e .",
    )
    .pip_install("pydantic==1.10.13", "hf_transfer")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .pip_install("albumentations==1.4.3")
    .add_local_file("dataset-config.toml", "/dataset-config.toml")
)

volume = Volume.from_name("kohya-volume", create_if_missing=True)
cache_vol = Volume.from_name("hf-hub-cache", create_if_missing=True)
OUTPUT_DIR = "/outputs"


# =============================================================================
# LoRA -> Base Model Merge Logic
# =============================================================================

MERGE_SCRIPT = r'''
import sys
import os
import torch
from safetensors.torch import load_file, save_file

def merge_lora_into_dit(dit_path, lora_path, output_path, strength=1.0):
    print(f"Loading base DiT: {dit_path}")
    print(f"  (this is ~28GB for 14B fp16 — loading on CPU)")
    base_sd = load_file(dit_path, device="cpu")
    print(f"  Loaded {len(base_sd)} base model keys")

    base_key_list = sorted(base_sd.keys())
    print(f"\n  First 10 base model keys:")
    for k in base_key_list[:10]:
        print(f"    {k}")

    print(f"Loading Lightning LoRA: {lora_path}")
    lora_sd = load_file(lora_path, device="cpu")
    print(f"  Loaded {len(lora_sd)} LoRA keys")

    down_keys = [k for k in sorted(lora_sd.keys()) if ".lora_down.weight" in k]
    if down_keys:
        print(f"\n  Sample LoRA down key: {down_keys[0]}")

    base_keys = set(base_sd.keys())
    lora_pairs = {}
    unmapped_keys = []

    for key in lora_sd:
        if ".lora_down.weight" not in key:
            continue

        down_key = key
        up_key = key.replace(".lora_down.weight", ".lora_up.weight")
        alpha_key = key.replace(".lora_down.weight", ".alpha")

        if up_key not in lora_sd:
            continue

        module_path = key.replace(".lora_down.weight", "")
        candidates = [f"{module_path}.weight", module_path]
        for prefix in ["diffusion_model.", "lora_unet_", "lora_te_"]:
            if module_path.startswith(prefix):
                stripped = module_path[len(prefix):]
                candidates.extend([f"{stripped}.weight", stripped])
        if not module_path.startswith("diffusion_model."):
            candidates.extend([f"diffusion_model.{module_path}.weight", f"diffusion_model.{module_path}"])

        base_key = None
        for candidate in candidates:
            if candidate in base_keys:
                base_key = candidate
                break

        if base_key is None:
            unmapped_keys.append(key)
            if len(unmapped_keys) <= 3:
                print(f"  WARNING: Cannot map: {key}")
            continue

        alpha = lora_sd[alpha_key].item() if alpha_key in lora_sd else None
        lora_pairs[base_key] = {"down": lora_sd[down_key], "up": lora_sd[up_key], "alpha": alpha}

    print(f"\n  Found {len(lora_pairs)} LoRA layer pairs to merge")
    if unmapped_keys:
        print(f"  WARNING: {len(unmapped_keys)} keys could not be mapped")
    if len(lora_pairs) == 0:
        print("  ERROR: No LoRA pairs mapped — aborting merge")
        return False

    merged_count = 0
    for base_key, pair in lora_pairs.items():
        down = pair["down"].float()
        up = pair["up"].float()
        alpha = pair["alpha"]
        rank = down.shape[0]
        scale = strength * (alpha / rank) if alpha is not None else strength
        base_weight = base_sd[base_key].float()

        if down.dim() == 2 and up.dim() == 2:
            delta = (up @ down) * scale
        elif down.dim() == 5 and up.dim() == 5:
            if up.shape[2:] == (1, 1, 1):
                down_2d = down.reshape(rank, -1)
                up_2d = up.reshape(up.shape[0], rank)
                delta = (up_2d @ down_2d).reshape(base_weight.shape) * scale
            else:
                continue
        elif down.dim() == 3 and up.dim() == 3:
            down_2d = down.reshape(rank, -1)
            up_2d = up.reshape(up.shape[0], rank)
            delta = (up_2d @ down_2d).reshape(base_weight.shape) * scale
        else:
            continue

        base_sd[base_key] = (base_weight + delta).to(base_sd[base_key].dtype)
        merged_count += 1

    print(f"  Merged {merged_count}/{len(lora_pairs)} layers (strength={strength})")
    print(f"  Saving merged DiT to: {output_path}")
    save_file(base_sd, output_path)
    merged_size_gb = os.path.getsize(output_path) / (1024**3)
    print(f"  Saved ({merged_size_gb:.1f} GB)")
    del base_sd, lora_sd
    return True

if __name__ == "__main__":
    dit_path = sys.argv[1]
    lora_path = sys.argv[2]
    output_path = sys.argv[3]
    strength = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    success = merge_lora_into_dit(dit_path, lora_path, output_path, strength)
    sys.exit(0 if success else 1)
'''


# =============================================================================
# Training
# =============================================================================

@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={OUTPUT_DIR: volume, "/cache": cache_vol, "/datasets": dataset_volume},
    timeout=60 * 60 * 24,
    secrets=[Secret.from_name("my-huggingface-secret")],
)
def train(noise_level: str, merge_preset: str = ""):
    import subprocess, glob, threading
    import huggingface_hub, itertools

    # merge_preset param overrides module-level MERGE_PRESET.
    # Empty string "" means "use module default"; "none" means "force no merge".
    effective_merge = MERGE_PRESET
    if merge_preset == "none":
        effective_merge = None
    elif merge_preset:
        effective_merge = merge_preset

    img_count = len(list(itertools.chain(Path("/datasets").rglob("*.png"), Path("/datasets").rglob("*.webp"), Path("/datasets").rglob("*.jpg"))))
    vid_count = len(list(Path("/datasets").rglob("*.mp4")))
    print(f"Dataset volume: {img_count} images, {vid_count} videos")

    is_high = noise_level == "high"
    label = "HIGH-NOISE" if is_high else "LOW-NOISE"
    expert = EXPERT_CONFIG[noise_level]

    _stop_committer = threading.Event()
    def _periodic_commit(interval_seconds=300):
        while not _stop_committer.is_set():
            _stop_committer.wait(interval_seconds)
            if _stop_committer.is_set(): break
            try:
                n = len(glob.glob(os.path.join(OUTPUT_DIR, "**/*.safetensors"), recursive=True))
                if n > 0: volume.commit()
            except Exception: pass
    threading.Thread(target=_periodic_commit, daemon=True).start()

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    name = f"{OUTPUT_NAME}-{noise_level}-{timestamp}"
    run_output_dir = f"{OUTPUT_DIR}/{OUTPUT_NAME}"
    os.makedirs(run_output_dir, exist_ok=True)

    print("=" * 60)
    print(f"  Wan 2.2 I2V A14B — {label} Expert" + (" — MERGED" if effective_merge else ""))
    print(f"  Output: {name}")
    if effective_merge:
        print(f"  Merge: {effective_merge} (strength={MERGE_STRENGTH})")
    print("=" * 60)

    SCRIPT_PREFIX = "src/musubi_tuner/" if os.path.exists("src/musubi_tuner/wan_train_network.py") else ""

    # Resume
    resume_weights = None
    resume_dir = f"{OUTPUT_DIR}/resume_checkpoints"
    os.makedirs(resume_dir, exist_ok=True)
    candidates = sorted(glob.glob(f"{resume_dir}/*.safetensors"), key=os.path.getmtime, reverse=True)
    if candidates:
        resume_weights = candidates[0]
        print(f"  RESUME: {resume_weights}")

    # Download models
    comfy_22 = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
    comfy_21 = "Comfy-Org/Wan_2.1_ComfyUI_repackaged"

    def cached_download(repo_id, filename):
        try:
            return huggingface_hub.hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=True)
        except Exception:
            return huggingface_hub.hf_hub_download(repo_id=repo_id, filename=filename)

    dit_file = f"split_files/diffusion_models/wan2.2_i2v_{'high' if is_high else 'low'}_noise_14B_fp16.safetensors"
    dit_path = cached_download(comfy_22, dit_file)
    vae_path = cached_download(comfy_21, "split_files/vae/wan_2.1_vae.safetensors")
    t5_path = cached_download("Wan-AI/Wan2.1-I2V-14B-720P", "models_t5_umt5-xxl-enc-bf16.pth")
    cache_vol.commit()

    # LoRA merge (optional — only if MERGE_PRESET / merge_preset param is set)
    if effective_merge is not None:
        print(f"\n{'='*60}")
        print(f"  LORA MERGE — {label} expert")
        print(f"  Preset: {effective_merge} | Strength: {MERGE_STRENGTH}")
        print(f"{'='*60}")

        preset = MERGE_PRESETS.get(effective_merge)
        if preset is None:
            print(f"  ERROR: Unknown merge preset '{effective_merge}'")
            print(f"  Available presets: {', '.join(MERGE_PRESETS.keys())}")
            print(f"  Falling back to stock DiT.")
        else:
            task_files = preset.get(SCRIPT_TASK)
            if task_files is None:
                print(f"  ERROR: Preset '{effective_merge}' has no {SCRIPT_TASK} files. Falling back to stock DiT.")
            else:
                merge_filename = task_files.get(noise_level)
                if merge_filename is None:
                    print(f"  ERROR: Preset '{effective_merge}' has no {SCRIPT_TASK}/{noise_level} file. Falling back to stock DiT.")
                else:
                    merged_cache_dir = "/cache/merged_dits"
                    os.makedirs(merged_cache_dir, exist_ok=True)
                    merge_tag = f"wan22_{SCRIPT_TASK}_{noise_level}_{effective_merge}_s{MERGE_STRENGTH}"
                    merged_dit_path = f"{merged_cache_dir}/{merge_tag}.safetensors"

                    if os.path.exists(merged_dit_path):
                        print(f"  [CACHED] Merged DiT: {merged_dit_path}")
                        dit_path = merged_dit_path
                    else:
                        try:
                            merge_lora_path = cached_download(preset["repo_id"], merge_filename)
                        except Exception as e:
                            print(f"  ERROR downloading merge LoRA: {e}")
                            merge_lora_path = None

                        if merge_lora_path:
                            with open("/tmp/merge_lora.py", "w") as f:
                                f.write(MERGE_SCRIPT)
                            result = subprocess.run([
                                "python", "/tmp/merge_lora.py",
                                dit_path, merge_lora_path, merged_dit_path, str(MERGE_STRENGTH),
                            ])
                            if result.returncode == 0 and os.path.exists(merged_dit_path):
                                cache_vol.commit()
                                dit_path = merged_dit_path
                            else:
                                print(f"  WARNING: Merge failed. Using stock DiT.")

    # Cache latents
    subprocess.run(["python", f"{SCRIPT_PREFIX}wan_cache_latents.py",
        "--dataset_config", "/dataset-config.toml", "--vae", vae_path, "--vae_cache_cpu", "--i2v"], check=True)

    # Cache text encoder
    subprocess.run(["python", f"{SCRIPT_PREFIX}wan_cache_text_encoder_outputs.py",
        "--dataset_config", "/dataset-config.toml", "--t5", t5_path, "--batch_size", "16", "--fp8_t5"], check=True)

    # Train — I2V boundary: 900
    min_ts, max_ts = ("900", "1000") if is_high else ("0", "900")
    train_cmd = [
        "accelerate", "launch", "--num_cpu_threads_per_process", "1", "--mixed_precision", "fp16",
        f"{SCRIPT_PREFIX}wan_train_network.py",
        "--task", "i2v-A14B",
        "--dit", dit_path, "--vae", vae_path, "--t5", t5_path,
        "--dataset_config", "/dataset-config.toml",
        "--sdpa", "--mixed_precision", "fp16", "--fp8_base", "--fp8_scaled", "--vae_cache_cpu",
        "--min_timestep", min_ts, "--max_timestep", max_ts, "--preserve_distribution_shape",
        "--optimizer_type", OPTIMIZER, "--optimizer_args", "weight_decay=0.01",
        "--learning_rate", expert["learning_rate"],
        "--lr_scheduler", LR_SCHEDULER, "--lr_scheduler_min_lr_ratio", MIN_LR_RATIO, "--lr_scheduler_power", LR_SCHEDULER_POWER,
        "--gradient_checkpointing", "--max_data_loader_n_workers", "2", "--persistent_data_loader_workers",
        "--network_module", "networks.lora_wan", "--network_dim", expert["network_dim"], "--network_alpha", expert["network_alpha"],
        "--timestep_sampling", "shift", "--discrete_flow_shift", DISCRETE_FLOW_SHIFT,
        "--max_train_epochs", expert["max_epochs"], "--save_every_n_epochs", expert["save_every"],
        "--seed", SEED, "--output_dir", run_output_dir, "--output_name", name,
        "--log_with", "tensorboard", "--logging_dir", f"{run_output_dir}/logs",
    ]
    if resume_weights:
        train_cmd += ["--network_weights", resume_weights]

    result = subprocess.run(train_cmd)
    print(f"\nTraining exit code: {result.returncode}")
    _stop_committer.set()
    volume.commit()


@app.local_entrypoint()
def run_high():
    call = train.spawn("high")
    print(f"Training dispatched! ID: {call.object_id}")

@app.local_entrypoint()
def run_low():
    call = train.spawn("low")
    print(f"Training dispatched! ID: {call.object_id}")

@app.local_entrypoint()
def run_high_merged():
    """Train high-noise expert with Lightning merge (overrides MERGE_PRESET)."""
    call = train.spawn("high", "lightning")
    print(f"Training dispatched (high + lightning merge)! ID: {call.object_id}")

@app.local_entrypoint()
def run_low_merged():
    """Train low-noise expert with Lightning merge (overrides MERGE_PRESET)."""
    call = train.spawn("low", "lightning")
    print(f"Training dispatched (low + lightning merge)! ID: {call.object_id}")
