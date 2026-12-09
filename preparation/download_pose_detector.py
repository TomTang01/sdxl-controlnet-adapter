"""Download the Sec. 3.2 pose detector into ./models/pose_detector (run once, from this folder):

    .venv\\Scripts\\python preparation\\download_pose_detector.py

Downloads (only config + safetensors weights):
  1. usyd-community/vitpose-plus-huge    ViTPose++-H keypoint model (top-down, COCO-17 keypoints)   ~3.6 GB
  2. PekingU/rtdetr_r50vd_coco_o365      RT-DETR person detector (finds the people ViTPose looks at) ~0.2 GB
"""
from pathlib import Path

from huggingface_hub import snapshot_download

MODELS = Path(__file__).resolve().parent.parent / "models" / "pose_detector"
REPOS = [("usyd-community/vitpose-plus-huge", "vitpose-plus-huge"),
         ("PekingU/rtdetr_r50vd_coco_o365", "rtdetr_r50vd_coco_o365")]


def folder_size_gb(path):
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e9


if __name__ == "__main__":
    for repo, name in REPOS:
        target = MODELS / name
        print(f"\n==> {repo} -> {target}")
        snapshot_download(repo_id=repo, local_dir=target, allow_patterns=["*.json", "*.safetensors", "*.txt"])
        if not any(target.glob("*.safetensors")):
            snapshot_download(repo_id=repo, local_dir=target, allow_patterns=["*.bin"])
        print(f"    {folder_size_gb(target):.2f} GB")
    print("\nDone.")
