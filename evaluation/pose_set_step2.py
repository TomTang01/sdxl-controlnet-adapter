"""Sec. 3.2 pose set, step 2 of 2.

Run from the sd-txt2img folder, after step 1 and after manual selectionin poses/eval_3.2/selection.txt:

    .venv\\Scripts\\python evaluation\\pose_set_step2.py

Writes the final set: poses/sd15_512x768/, poses/sdxl_832x1216/ and poses/eval_3.2/poses.json.
Paths and settings come from step 1.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pose_set_step1 import CAND, CANVASES, CATEGORIES, FINAL, N_FINAL, OUT

def finalize():
    entries = {e["name"]: e for e in json.loads((CAND / "candidates.json").read_text(encoding="utf-8"))["poses"]}
    keep = [l.split("#")[0].strip() for l in (OUT / "selection.txt").read_text(encoding="utf-8").splitlines()]
    keep = [n for n in keep if n]
    unknown = [n for n in keep if n not in entries]

    poses = []
    for c in CATEGORIES:
        chosen = [n for n in keep if entries[n]["category"] == c]
        if len(chosen) != N_FINAL:
            print(f"  note: {len(chosen)} '{c}' poses selected (planned: {N_FINAL})")
        for n in chosen:
            poses.append(dict(entries[n], file=f"{n}.png"))
    for name, (W, H) in CANVASES.items():
        folder = FINAL / f"{name}_{W}x{H}"
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir()
        for e in poses:
            shutil.copy2(CAND / f"{name}_{W}x{H}" / e["file"], folder / e["file"])
    meta = {"source": "COCO 2017 person keypoints (val2017 first, train2017 only to fill a category)",
            "plan": "plan/evaluation_plan_3.2.md",
            "keypoint_order": ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
                               "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip",
                               "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"],
            "canvases": {k: list(v) for k, v in CANVASES.items()}, "categories": CATEGORIES,
            "image_dirs": {k: f"poses/{k}_{W}x{H}" for k, (W, H) in CANVASES.items()},
            "train2017_image_ids_to_exclude_from_training": sorted(
                {e["coco_image_id"] for e in poses if e["coco_split"] == "train2017"}),
            "poses": poses}
    (OUT / "poses.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"Final set: {len(poses)} poses -> {FINAL} (sd15_512x768/, sdxl_832x1216/) and {OUT / 'poses.json'}")


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    finalize()


if __name__ == "__main__":
    main()
