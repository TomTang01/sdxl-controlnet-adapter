"""Download the SD1.5 parts used by the notebooks into ./models/sd1.5 and ./models/vae (run once).

Downloads:
  1. UNet           - SD1.5 denoiser (fp16)
  2. VAE            - stabilityai/sd-vae-ft-mse (improved SD1.5 VAE) + the original SD1.5 VAE as fallback
  3. CLIP           - ViT-L/14 text encoder (fp16) + tokenizer
  4. Scheduler      - config only (the notebook turns it into DPM++ 2M Karras)
"""
from pathlib import Path

from huggingface_hub import snapshot_download

MODELS = Path(__file__).resolve().parent.parent / "models"

SD_REPOS = ["sd-legacy/stable-diffusion-v1-5", "stable-diffusion-v1-5/stable-diffusion-v1-5"]
SD_FILES = [
    "model_index.json",
    "scheduler/scheduler_config.json",
    "tokenizer/*",
    "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors",
    "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
]

VAE_REPO = "stabilityai/sd-vae-ft-mse"
VAE_FILES = ["config.json", "diffusion_pytorch_model.safetensors"]


def download(repos, files, target):
    last_error = None
    for repo in repos:
        try:
            print(f"\n==> {repo} -> {target}")
            snapshot_download(repo_id=repo, local_dir=target, allow_patterns=files)
            return
        except Exception as e:
            print(f"    failed: {e}")
            last_error = e
    raise SystemExit(f"Could not download {repos[0]}: {last_error}")


def folder_size_gb(path):
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e9


if __name__ == "__main__":
    download(SD_REPOS, SD_FILES, MODELS / "sd1.5" / "stable-diffusion-v1-5")
    download([VAE_REPO], VAE_FILES, MODELS / "vae" / "sd-vae-ft-mse")
    print(f"\nDone. models/ is {folder_size_gb(MODELS):.2f} GB")
