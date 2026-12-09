"""Download the OpenPose ControlNets into ./models/openpose (run once, from the sd-txt2img folder):

    .venv\\Scripts\\python preparation\\download_controlnets.py

Downloads:
  1. SD1.5 - lllyasviel/control_v11p_sd15_openpose (official, ControlNet 1.1), fp16    ~0.7 GB
  2. SDXL  - xinsir/controlnet-openpose-sdxl-1.0 (community; best pose mAP on its card) ~2.5 GB
"""
from pathlib import Path

from huggingface_hub import snapshot_download

MODELS = Path(__file__).resolve().parent.parent / "models"

CONTROLNETS = [
    ("lllyasviel/control_v11p_sd15_openpose",
     ["config.json", "diffusion_pytorch_model.fp16.safetensors"],
     MODELS / "openpose" / "control_v11p_sd15_openpose"),
    ("xinsir/controlnet-openpose-sdxl-1.0",
     ["config.json", "diffusion_pytorch_model.safetensors"],   # skip the *_twins variant and the sample images
     MODELS / "openpose" / "controlnet-openpose-sdxl-1.0-xinsir"),
]


def folder_size_gb(path):
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e9


if __name__ == "__main__":
    for repo, files, target in CONTROLNETS:
        print(f"\n==> {repo} -> {target}")
        snapshot_download(repo_id=repo, local_dir=target, allow_patterns=files)
        print(f"    {folder_size_gb(target):.2f} GB")
    print("\nDone.")
