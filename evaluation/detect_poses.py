"""Sec. 3.2 pose detector: RT-DETR finds the people, ViTPose++-H puts COCO-17 keypoints on each one.
Models come from models/pose_detector/
Run preparation\\download_pose_detector.py first.

Two modes, run from the sd-txt2img folder (see README.md):

  .venv\\Scripts\\python evaluation\\detect_poses.py --ceiling

  .venv\\Scripts\\python evaluation\\detect_poses.py <folder>
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, RTDetrForObjectDetection, VitPoseForPoseEstimation
import scipy.ndimage


HERE = Path(__file__).resolve().parent.parent
DET_DIR = HERE / "models" / "pose_detector" / "rtdetr_r50vd_coco_o365"
POSE_DIR = HERE / "models" / "pose_detector" / "vitpose-plus-huge"
POSES_JSON = HERE / "poses" / "eval_3.2" / "poses.json"
MIN_SCORE = 0.3                                     # keep people with detector score >= this
COCO = HERE / "data" / "coco"

COCO_EXPERT = 0
PERSON_LABEL = 0

SIGMAS = np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89]) / 10


class PoseDetector:
    def __init__(self, device=None, det_dir=DET_DIR, pose_dir=POSE_DIR):
        for d in (det_dir, pose_dir):
            if not Path(d).exists():
                sys.exit(f"Run preparation\download_pose_detector.py first")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.det_proc = AutoProcessor.from_pretrained(det_dir)
        self.det = RTDetrForObjectDetection.from_pretrained(det_dir).to(self.device).eval()
        self.pose_proc = AutoProcessor.from_pretrained(pose_dir)
        self.pose = VitPoseForPoseEstimation.from_pretrained(pose_dir, dtype=self.dtype).to(self.device).eval()

    @torch.no_grad()
    def __call__(self, image, min_score=0.3):
        """PIL image -> list of people: {"bbox": [x, y, w, h], "score": s, "keypoints": [x, y, conf] * 17}."""
        image = image.convert("RGB")
        inputs = self.det_proc(images=image, return_tensors="pt").to(self.device)
        out = self.det(**inputs)
        res = self.det_proc.post_process_object_detection(
            out, target_sizes=torch.tensor([(image.height, image.width)]), threshold=min_score)[0]
        keep = res["labels"] == PERSON_LABEL
        boxes, scores = res["boxes"][keep].float().cpu().numpy(), res["scores"][keep].float().cpu().numpy()
        if len(boxes) == 0:
            return []
        boxes[:, 2] -= boxes[:, 0]; boxes[:, 3] -= boxes[:, 1]          # VOC (x1, y1, x2, y2) -> COCO (x, y, w, h)
        inputs = self.pose_proc(image, boxes=[boxes], return_tensors="pt").to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        n = inputs["pixel_values"].shape[0]
        out = self.pose(**inputs, dataset_index=torch.full((n,), COCO_EXPERT, dtype=torch.long, device=self.device))
        out.heatmaps = out.heatmaps.float()   # model runs in fp16 on the GPU; scipy post-processing needs fp32
        people = self.pose_proc.post_process_pose_estimation(out, boxes=[boxes])[0]
        result = []
        for box, score, p in zip(boxes, scores, people):
            kp = np.concatenate([p["keypoints"].float().cpu().numpy(), p["scores"].float().cpu().numpy()[:, None]], 1)
            result.append({"bbox": [round(float(v), 2) for v in box], "score": round(float(score), 4),
                           "keypoints": [round(float(v), 3) for v in kp.ravel()]})
        return result


def oks(gt_kp, area, det_kp):
    g, d = np.asarray(gt_kp, float).reshape(17, 3), np.asarray(det_kp, float).reshape(17, 3)
    vis = g[:, 2] > 0
    if not vis.any():
        return 0.0
    d2 = ((g[:, :2] - d[:, :2]) ** 2).sum(1)
    e = d2 / (2 * (2 * SIGMAS) ** 2 * (area + np.spacing(1)))
    return float(np.exp(-e[vis]).mean())


def run_folder(folder, out_path, min_score):
    folder = Path(folder)
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")
                   and not p.stem.endswith("_pose"))
    if not files:
        sys.exit(f"no images under {folder}")
    det = PoseDetector()
    print(f"{len(files)} images | device {det.device}")
    results, t0 = {}, time.time()
    for i, f in enumerate(files, 1):
        results[f.relative_to(folder).as_posix()] = det(Image.open(f), min_score)
        if i % 50 == 0 or i == len(files):
            print(f"  {i}/{len(files)}  ({(time.time() - t0) / i:.2f} s/image)", flush=True)
    out_path = Path(out_path) if out_path else folder / "detections.json"
    out_path.write_text(json.dumps({"detector": "RT-DETR r50 (person) + ViTPose++-H (COCO head)",
                                    "min_score": min_score, "images": results}, indent=1), encoding="utf-8")
    print(f"-> {out_path}")


def run_ceiling(min_score):
    meta = json.loads(POSES_JSON.read_text(encoding="utf-8"))
    det = PoseDetector()
    rows, results = [], {}
    for p in meta["poses"]:
        photo = COCO / p["coco_split"] / p["coco_file"]
        if not photo.exists() and p.get("coco_url"):
            photo.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(p["coco_url"], photo)

        if not photo.exists():
            print(f"  skipping {p['name']}: no photo")
            continue
        people = det(Image.open(photo), min_score)
        results[p["name"]] = people
        best = max((oks(p["coco_keypoints"], p["coco_area"], q["keypoints"]) for q in people), default=0.0)
        rows.append((p["category"], p["name"], best, len([q for q in people if q["score"] >= 0.5])))
    (POSES_JSON.parent / "ceiling_detections.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"\n{'pose':16s} OKS   people")
    for c, n, o, k in rows:
        print(f"{n:16s} {o:.2f}  {k}")
    print("\ncategory     mean OKS  OKS>=0.5  OKS>=0.75")
    for c in meta["categories"] + ["all"]:
        v = np.array([o for cc, _, o, _ in rows if c in (cc, "all")])
        print(f"{c:12s} {v.mean():.3f}     {(v >= .5).mean():.0%}       {(v >= .75).mean():.0%}")
    print("\n(The COCO photos all contain exactly one person, so 'people' should be 1.)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", help="folder of generated images")
    ap.add_argument("--ceiling", action="store_true", help="check the detector on the 32 original COCO photos")
    args = ap.parse_args()
    if args.ceiling:
        run_ceiling(MIN_SCORE)
    elif args.folder:
        run_folder(args.folder, None, MIN_SCORE)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
