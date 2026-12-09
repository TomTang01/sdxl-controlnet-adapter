"""Sec. 3.4: make the photo and sample list the latent map L is fitted on: data/latent_map_3.4/samples.json.

    .venv\\Scripts\\python train_map\\make_latent_map_samples.py --out data/latent_map_3.4/samples_new.json
"""
import argparse
import json
import os
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "evaluation"))        # pose_set_step1.py: load_split
import pose_set_step1 as ps1

SETTINGS = dict(N_PHOTOS=200, T_PER_PHOTO=4, EMPTY_PROMPT_FRAC=0.15, HELDOUT_EVERY=10, MIN_PERSON_FRAC=0.4,
                MIN_CROP_W=400, SEED=0)
SIZES = {"sd15": [512, 768], "sdxl": [1024, 1536]}
POSES_JSON = Path("poses/eval_3.2/poses.json")


def crop_box(W, H, bbox):
    """2:3 crop centered on the box, kept inside the photo: [x0, y0, w, h]."""
    ch = min(H, W * 3 / 2)
    cw = ch * 2 / 3
    cx, cy = bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2
    x0 = min(max(cx - cw / 2, 0), W - cw)
    y0 = min(max(cy - ch / 2, 0), H - ch)
    return [int(x0), int(y0), int(cw), int(ch)]


def select_photos(coco, exclude, s):
    imgs = {im["id"]: im for im in coco["images"]}
    main = {}
    for a in coco["annotations"]:
        im = imgs[a["image_id"]]
        if a["iscrowd"] or a["bbox"][3] < s["MIN_PERSON_FRAC"] * im["height"]:
            continue
        if a["image_id"] not in main or a["bbox"][2] * a["bbox"][3] > main[a["image_id"]]["bbox"][2] * main[a["image_id"]]["bbox"][3]:
            main[a["image_id"]] = a
    pool = sorted(iid for iid in main if iid not in exclude
                  and crop_box(imgs[iid]["width"], imgs[iid]["height"], main[iid]["bbox"])[2] >= s["MIN_CROP_W"])
    rng = np.random.default_rng(s["SEED"])
    chosen = [pool[i] for i in rng.permutation(len(pool))[:s["N_PHOTOS"]]]
    photos = [dict(photo_id=iid, file=f"data/coco/train2017/{iid:012d}.jpg",
                   split="heldout" if i % s["HELDOUT_EVERY"] == 0 else "train",
                   width=imgs[iid]["width"], height=imgs[iid]["height"],
                   crop=crop_box(imgs[iid]["width"], imgs[iid]["height"], main[iid]["bbox"]))
              for i, iid in enumerate(chosen)]
    return photos, rng, len(pool)


def make_samples(photos, captions, rng, s):
    n_t, out = s["T_PER_PHOTO"], []
    for p in photos:
        caps = captions[p["photo_id"]]
        for k in range(n_t):
            t = int(rng.integers(1000 * k // n_t, 1000 * (k + 1) // n_t))
            caption = "" if rng.random() < s["EMPTY_PROMPT_FRAC"] else caps[int(rng.integers(len(caps)))]
            out.append(dict(sample_id=f"{p['photo_id']:012d}_k{k}", photo_id=p["photo_id"], split=p["split"], t=t,
                            caption=caption, noise_seed=int(rng.integers(0, 2 ** 63))))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/latent_map_3.4/samples.json")
    ap.add_argument("--force", action="store_true", help="overwrite an existing file")
    args = ap.parse_args()
    os.chdir(HERE)
    out = Path(args.out)
    if out.exists() and not args.force:
        sys.exit(f"{out} exists: L and the adapter were made from it. Use --out <new file>, or --force to overwrite.")
    exclude = {p["coco_image_id"] for p in json.loads(POSES_JSON.read_text(encoding="utf-8"))["poses"]}
    coco = ps1.load_split("train")
    with zipfile.ZipFile(ps1.DATA / "annotations_trainval2017.zip") as z:
        caps = json.load(z.open("annotations/captions_train2017.json"))["annotations"]
    captions = defaultdict(list)
    for c in caps:
        captions[c["image_id"]].append(c["caption"].strip())
    photos, rng, n_pool = select_photos(coco, exclude, SETTINGS)
    samples = make_samples(photos, captions, rng, SETTINGS)
    meta = dict(script="train_map/make_latent_map_samples.py", made=time.strftime("%Y-%m-%d %H:%M"),
                settings=SETTINGS, sizes=SIZES, photos=photos, samples=samples)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    n_held = sum(p["split"] == "heldout" for p in photos)
    print(f"{n_pool} photos qualify; {len(photos)} chosen ({len(photos) - n_held} train, {n_held} held out), "
          f"{len(samples)} samples -> {out}")


if __name__ == "__main__":
    main()
