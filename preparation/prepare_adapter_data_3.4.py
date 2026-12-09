"""Sec. 3.4b: training data for the adapter (plan/adapter_plan_3.4.md, Sec. 2).

    .venv\\Scripts\\python preparation\\prepare_adapter_data_3.4.py              (4,000 train + 200 val photos)
"""
import argparse
import json
import os
import shutil
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageChops
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "train_map"))         # encode.py, load_models.py
sys.path.insert(0, str(HERE / "evaluation"))        # pose_set_step1.py
import pose_set_step1 as mps
from encode import check_finite, encode_image, encode_prompt_sd15, encode_prompt_sdxl, load_photo
from load_models import load_text, load_vae

DATA = Path("data/coco")
OUT = Path("data/adapter_3.4")
SAMPLE_PROMPT = "photo of knight, helmet, armor, full body"
MIN_KP, MIN_HEIGHT, MIN_CROP_W = 8, 0.4, 360
N_TRAIN, N_VAL, SEED = 4000, 200, 0            # photos (first N_VAL of a fixed shuffle = validation)
SIZE = (768, 1152)                                  # SDXL training size W H (multiples of 64)


def crop_box(W, H, bbox):
    ch = min(H, W * 3 / 2)
    cw = ch * 2 / 3
    cx, cy = bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2
    x0 = min(max(cx - cw / 2, 0), W - cw)
    y0 = min(max(cy - ch / 2, 0), H - ch)
    return [int(x0), int(y0), int(cw), int(ch)]


def skeleton(people, crop, size):
    """OpenPose skeleton of everyone in the crop on a (width, height) canvas."""
    x0, y0, cw, ch = crop
    W, H = size
    s = W / cw
    canvas, n = Image.new("RGB", size), 0
    for k in people:
        k = k.copy()
        k[:, 0] = (k[:, 0] - x0) * s
        k[:, 1] = (k[:, 1] - y0) * s
        inside = (k[:, 0] >= 0) & (k[:, 0] < W) & (k[:, 1] >= 0) & (k[:, 1] < H)
        k[~inside, 2] = 0
        if (k[:, 2] > 0).sum() < 2:
            continue
        canvas = ImageChops.lighter(canvas, mps.draw_openpose(k, W, H))
        n += 1
    return canvas, n


def select(n_train, n_val, seed):
    zp = DATA / "annotations_trainval2017.zip"
    kp_json = DATA / "person_keypoints_train2017.json"
    if not kp_json.exists():
        with zipfile.ZipFile(zp) as z, z.open("annotations/person_keypoints_train2017.json") as src, \
                open(kp_json, "wb") as dst:
            shutil.copyfileobj(src, dst)
    with zipfile.ZipFile(zp) as z:
        cap = json.loads(z.read("annotations/captions_train2017.json"))
    captions = defaultdict(list)
    for a in cap["annotations"]:
        captions[a["image_id"]].append(" ".join(a["caption"].split()))
    kp = json.loads(kp_json.read_text(encoding="utf-8"))
    images = {im["id"]: im for im in kp["images"]}
    people = defaultdict(list)
    for a in kp["annotations"]:
        if not a.get("iscrowd") and a.get("num_keypoints", 0) > 0:
            people[a["image_id"]].append(a)
    exclude = set(json.loads(Path("poses/eval_3.2/poses.json").read_text(encoding="utf-8"))
                  ["train2017_image_ids_to_exclude_from_training"])
    cand = Path("poses/eval_3.2/candidates/candidates.json")
    if cand.exists():
        exclude |= {p["coco_image_id"] for p in json.loads(cand.read_text(encoding="utf-8"))["poses"]}
    pool = {}
    for iid, anns in people.items():
        if iid in exclude or not captions[iid]:
            continue
        im = images[iid]
        good = [a for a in anns if a["num_keypoints"] >= MIN_KP and a["bbox"][3] >= MIN_HEIGHT * im["height"]]
        if not good:
            continue
        box = crop_box(im["width"], im["height"], max(good, key=lambda a: a["bbox"][2] * a["bbox"][3])["bbox"])
        if box[2] >= MIN_CROP_W:
            pool[iid] = box
    ids = sorted(pool)
    order = [ids[j] for j in np.random.default_rng(seed).permutation(len(ids))]
    if n_val + n_train > len(order):
        sys.exit(f"only {len(order)} photos qualify")
    chosen = [(iid, "val" if r < n_val else "train") for r, iid in enumerate(order[:n_val + n_train])]
    photos = [dict(photo_id=iid, split=split, file=f"data/coco/train2017/{images[iid]['file_name']}",
                   coco_url=images[iid]["coco_url"], width=images[iid]["width"], height=images[iid]["height"],
                   crop=pool[iid], captions=captions[iid][:5]) for iid, split in chosen]
    kps = {iid: [mps.kp_array(a) for a in people[iid]] for iid, _ in chosen}
    print(f"{len(pool):,} photos qualify; using {n_train} train + {n_val} val", flush=True)
    return photos, kps


def download(photos):
    def fetch(p):
        dest = Path(p["file"])
        if dest.exists():
            return "on disk"
        dest.parent.mkdir(parents=True, exist_ok=True)
        err = None
        for attempt in range(3):
            tmp = dest.with_suffix(".part")
            try:
                with urllib.request.urlopen(p["coco_url"], timeout=60) as r:
                    tmp.write_bytes(r.read())
                with Image.open(tmp) as f:
                    f.verify()
                tmp.replace(dest)
                return "downloaded"
            except Exception as e:
                err = e
                tmp.unlink(missing_ok=True)
                time.sleep(2 * (attempt + 1))
        return f"failed ({err})"
    t0 = time.time()
    with ThreadPoolExecutor(8) as pool:
        status = list(pool.map(fetch, photos))
    n_new = sum(s == "downloaded" for s in status)
    failed = [p for p, s in zip(photos, status) if s.startswith("failed")]
    print(f"photos: {n_new} downloaded, {len(photos) - n_new - len(failed)} already on disk, {len(failed)} failed "
          f"({time.time() - t0:.0f} s)", flush=True)
    return [p for p, s in zip(photos, status) if not s.startswith("failed")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.parse_args()
    os.chdir(HERE)
    W, H = SIZE
    if W % 64 or H % 64:
        sys.exit("--size must be multiples of 64 (the SD1.5 ControlNet runs at half size)")
    (OUT / "samples").mkdir(parents=True, exist_ok=True)
    photos, kps = select(N_TRAIN, N_VAL, SEED)
    photos = download(photos)
    for p in photos:                               # skeleton people count, for the manifest
        p["n_people"] = skeleton(kps[p["photo_id"]], p["crop"], (W // 2, H // 2))[1]
    photos = [p for p in photos if p["n_people"] > 0]
    manifest = dict(plan="plan/adapter_plan_3.4.md", made=time.strftime("%Y-%m-%d %H:%M"), size=[W, H],
                    skeleton_size=[W // 2, H // 2], seed=SEED, sample_prompt=SAMPLE_PROMPT,
                    filter=dict(min_keypoints=MIN_KP, min_height=MIN_HEIGHT, min_crop_w=MIN_CROP_W), photos=photos)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    todo = [p for p in photos if not (OUT / "samples" / f"{p['photo_id']:012d}.safetensors").exists()]
    print(f"{len(photos)} photos in the manifest ({sum(p['split'] == 'train' for p in photos)} train), "
          f"{len(photos) - len(todo)} already prepared, {len(todo)} to do", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, (clip15,) = load_text("sd15")
    _, (clip_l, clip_g) = load_text("sdxl")
    clip15, clip_l, clip_g = clip15.to(device), clip_l.to(device), clip_g.to(device)
    if not (OUT / "common.safetensors").exists():
        pos_t, pos_p = encode_prompt_sdxl(tok, clip_l, clip_g, SAMPLE_PROMPT)
        save_file({"sd15_empty": encode_prompt_sd15(tok, clip15, "")[0].half().cpu().contiguous(),
                   "sample_sdxl_tokens": pos_t[0].half().cpu().contiguous(),
                   "sample_sdxl_pooled": pos_p[0].half().cpu().contiguous(),
                   "sample_sd15_tokens": encode_prompt_sd15(tok, clip15, SAMPLE_PROMPT)[0].half().cpu().contiguous()},
                  str(OUT / "common.safetensors"), metadata={"sample_prompt": SAMPLE_PROMPT})
    if not todo:
        return
    vae = load_vae("sdxl").to(device)
    t0 = time.time()
    for n, p in enumerate(todo, 1):
        caps = p["captions"]
        enc = [encode_prompt_sdxl(tok, clip_l, clip_g, c) for c in caps]
        sk, _ = skeleton(kps[p["photo_id"]], p["crop"], (W // 2, H // 2))
        lat = encode_image(vae, load_photo(p["file"], p["crop"], (W, H)))
        tensors = {
            "latent": check_finite("latent", lat)[0].half().cpu().contiguous(),
            "skeleton": torch.from_numpy(np.asarray(sk, dtype=np.uint8)).permute(2, 0, 1).contiguous(),
            "sdxl_tokens": torch.cat([e[0] for e in enc]).half().cpu().contiguous(),
            "sdxl_pooled": torch.cat([e[1] for e in enc]).half().cpu().contiguous(),
            "sd15_tokens": torch.cat([encode_prompt_sd15(tok, clip15, c) for c in caps]).half().cpu().contiguous(),
        }
        path = OUT / "samples" / f"{p['photo_id']:012d}.safetensors"
        tmp = path.with_suffix(".tmp")
        save_file(tensors, str(tmp), metadata={"photo_id": str(p["photo_id"]), "split": p["split"]})
        tmp.replace(path)
        if n % 100 == 0 or n == len(todo):
            rate = (time.time() - t0) / n
            print(f"[prepare] {n}/{len(todo)}  {rate:.2f} s/photo, ~{rate * (len(todo) - n) / 60:.0f} min left",
                  flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
