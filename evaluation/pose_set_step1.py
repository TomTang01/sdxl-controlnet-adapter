"""Sec. 3.2 pose set, step 1 of 2: candidates from COCO ground-truth keypoints.

Run from the sd-txt2img folder:

    .venv\\Scripts\\python evaluation\\pose_set_step1.py

"""
import argparse
import json
import math
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent.parent
DATA = HERE / "data" / "coco"
OUT = HERE / "poses" / "eval_3.2"
CAND = OUT / "candidates"
FINAL = HERE / "poses"
ZIP_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"

CANVASES = {"sd15": (512, 768), "sdxl": (832, 1216)}
CATEGORIES = ["standing", "bend_over", "sitting", "side_view"]
N_CANDIDATES, N_FINAL = 15, 8
BODY_FRACTION = 0.75
MAX_WIDTH_FRACTION = 0.85

# COCO-17 keypoint order
NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = range(17)
CORE = [L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN]
MUST_BE_VISIBLE = [L_SH, R_SH, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN]

# OpenPose-18 drawing
OP_FROM_COCO = [NOSE, None, R_SH, R_EL, R_WR, L_SH, L_EL, L_WR, R_HIP, R_KN, R_AN, L_HIP, L_KN, L_AN,
                R_EYE, L_EYE, R_EAR, L_EAR]
OP_LIMBS = [(2, 3), (2, 6), (3, 4), (4, 5), (6, 7), (7, 8), (2, 9), (9, 10), (10, 11), (2, 12), (12, 13), (13, 14),
            (2, 1), (1, 15), (15, 17), (1, 16), (16, 18)]
OP_COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0),
             (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255),
             (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85)]


# doanload data
def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0)); done = 0; last = -1
        while chunk := r.read(1 << 20):
            f.write(chunk); done += len(chunk)
            if total > 20e6 and (pct := done * 100 // total) // 10 != last:
                last = pct // 10
                print(f"    {pct:3d}%  ({done / 1e6:.0f} / {total / 1e6:.0f} MB)", flush=True)
    tmp.replace(dest)


def load_split(split):
    js = DATA / f"person_keypoints_{split}2017.json"
    if not js.exists():
        zp = DATA / "annotations_trainval2017.zip"
        if not zp.exists():
            print(f"Downloading COCO annotations (241 MB) -> {zp}")
            download(ZIP_URL, zp)
        print(f"Extracting person_keypoints_{split}2017.json")
        with zipfile.ZipFile(zp) as z, z.open(f"annotations/person_keypoints_{split}2017.json") as src, \
                open(js, "wb") as dst:
            shutil.copyfileobj(src, dst)
    print(f"Loading {js.name}")
    coco = json.loads(js.read_text(encoding="utf-8"))
    for a in coco["annotations"]:
        a.pop("segmentation", None)
    return coco


def kp_array(ann):
    return np.array(ann["keypoints"], dtype=float).reshape(17, 3)


def features(k):
    """mid-shoulder, mid-hip, mid-ankle, torso length. y grows downward."""
    mid_sh, mid_hip = (k[L_SH, :2] + k[R_SH, :2]) / 2, (k[L_HIP, :2] + k[R_HIP, :2]) / 2
    mid_an = (k[L_AN, :2] + k[R_AN, :2]) / 2
    return mid_sh, mid_hip, mid_an, float(np.linalg.norm(mid_sh - mid_hip))


def tilt(k):
    """Torso angle from vertical, in degrees (0 = upright, 90 = horizontal)."""
    mid_sh, mid_hip, _, T = features(k)
    return math.degrees(math.atan2(abs(mid_sh[0] - mid_hip[0]), mid_hip[1] - mid_sh[1]))


def passes_filter(ann, img, n_people):
    """Single person, full body, big enough, upright. (Torso tilt is limited per category.)"""
    if n_people != 1 or ann["iscrowd"] or ann["num_keypoints"] < 15:
        return False
    k = kp_array(ann)
    if (k[CORE, 2] == 0).any() or (k[MUST_BE_VISIBLE, 2] != 2).any():
        return False
    if ann["bbox"][3] < 0.4 * img["height"]:
        return False
    mid_sh, mid_hip, mid_an, T = features(k)
    if T < 1:
        return False
    head_y = k[NOSE, 1] if k[NOSE, 2] > 0 else mid_sh[1] - 0.3 * T
    return head_y < mid_hip[1] and mid_sh[1] < mid_hip[1] < mid_an[1] and tilt(k) <= 50


def knee_angle(k, hip, knee, ankle):
    a, b = k[hip, :2] - k[knee, :2], k[ankle, :2] - k[knee, :2]
    c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def category(k):
    """First matching rule wins: sitting, side_view, bend_over, standing. None = not used."""
    mid_sh, mid_hip, _, T = features(k)
    t = tilt(k)
    legs = [(L_HIP, L_KN, L_AN), (R_HIP, R_KN, R_AN)]
    # on both feet: ankles below knees below hips, and at about the same height (no kick, jump or crawl)
    on_feet = (all(k[an, 1] > k[kn, 1] > k[hp, 1] for hp, kn, an in legs)
               and abs(k[L_AN, 1] - k[R_AN, 1]) < 0.4 * T)
    # sitting: both thighs closer to horizontal than vertical, feet below the knees (not a jump or a slide)
    if (t <= 35 and all(abs(k[kn, 1] - k[hp, 1]) < abs(k[kn, 0] - k[hp, 0]) for hp, kn, an in legs)
            and all(k[an, 1] > k[kn, 1] + 0.3 * T for hp, kn, an in legs)
            and all(k[kn, 1] > k[hp, 1] - 0.2 * T for hp, kn, an in legs)):
        return "sitting"
    # side view: shoulders and hips both overlap left-right (person seen in profile), upright, on both feet
    if (t <= 30 and on_feet and abs(k[L_SH, 0] - k[R_SH, 0]) < 0.25 * T
            and abs(k[L_HIP, 0] - k[R_HIP, 0]) < 0.25 * T):
        return "side_view"
    # bend over: torso tilted 20-50 degrees from vertical, standing on both feet
    if 20 < t <= 50 and on_feet:
        return "bend_over"
    # standing: upright torso, both legs fairly straight, feet together-ish and on the ground
    hip_w = max(abs(k[L_HIP, 0] - k[R_HIP, 0]), 0.25 * T)
    if (t <= 20 and on_feet and all(knee_angle(k, *leg) > 150 for leg in legs)
            and abs(k[L_AN, 0] - k[R_AN, 0]) <= 2 * hip_w):
        return "standing"
    return None


def norm_vector(k):
    """Core keypoints relative to the mid-hip, in torso lengths: what 'different poses' means for sampling."""
    _, mid_hip, _, T = features(k)
    return ((k[CORE, :2] - mid_hip) / T).ravel()


def pick_typical_and_varied(cands, n, seed=0):
    """Group the poses into n clusters (k-means on normalized keypoints) and take the most typical pose of each:
    varied across clusters, but each pick is an ordinary pose rather than an outlier. Biggest cluster first."""
    if n <= 0 or not cands:
        return []
    if len(cands) <= n:
        return list(cands)
    X = np.stack([norm_vector(c[2]) for c in cands])
    rng = np.random.default_rng(seed)
    C = [X[rng.integers(len(X))]]
    for _ in range(1, n):
        d2 = np.min(((X[:, None] - np.array(C)[None]) ** 2).sum(-1), axis=1)
        C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    C = np.array(C)
    for _ in range(100):
        lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), axis=1)
        newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(n)])
        if np.allclose(newC, C):
            break
        C = newC
    picks = []
    for j in sorted(range(n), key=lambda j: -(lab == j).sum()):
        idx = np.where(lab == j)[0]
        if len(idx):
            picks.append(int(idx[np.argmin(((X[idx] - C[j]) ** 2).sum(-1))]))
    rest = [i for i in range(len(cands)) if i not in picks]
    while len(picks) < n and rest:
        d = np.min(np.linalg.norm(X[rest][:, None] - X[picks][None], axis=2), axis=1)
        picks.append(rest.pop(int(np.argmin(d))))
    return [cands[i] for i in picks]


def pools_for(split, coco):
    images = {im["id"]: im for im in coco["images"]}
    n_people = {}
    for a in coco["annotations"]:
        n_people[a["image_id"]] = n_people.get(a["image_id"], 0) + 1
    pools = {c: [] for c in CATEGORIES}
    for a in coco["annotations"]:
        img = images[a["image_id"]]
        if passes_filter(a, img, n_people[a["image_id"]]):
            k = kp_array(a)
            c = category(k)
            if c:
                pools[c].append((a, img, k, split))
    return pools


def fit_transform(k, W, H):
    vis = k[:, 2] > 0
    x0, y0 = k[vis, :2].min(0); x1, y1 = k[vis, :2].max(0)
    s = min(BODY_FRACTION * H / max(y1 - y0, 1), MAX_WIDTH_FRACTION * W / max(x1 - x0, 1))
    return s, W / 2 - s * (x0 + x1) / 2, H / 2 - s * (y0 + y1) / 2


def transform(k, s, tx, ty):
    out = k.copy()
    out[:, 0] = np.where(k[:, 2] > 0, k[:, 0] * s + tx, 0)
    out[:, 1] = np.where(k[:, 2] > 0, k[:, 1] * s + ty, 0)
    return out


def openpose_points(k):
    """COCO-17 -> OpenPose-18 points (None where missing). Neck = midpoint of the shoulders."""
    pts = []
    for c in OP_FROM_COCO:
        if c is None:
            pts.append(tuple((k[L_SH, :2] + k[R_SH, :2]) / 2) if k[L_SH, 2] > 0 and k[R_SH, 2] > 0 else None)
        else:
            pts.append(tuple(k[c, :2]) if k[c, 2] > 0 else None)
    return pts


def draw_openpose(k, W, H, scale_ref=768):
    """Colored limb ellipses at 60% brightness + joint dots, on black (what the OpenPose ControlNets expect)."""
    img = Image.new("RGB", (W, H)); d = ImageDraw.Draw(img)
    stick = radius = 4 * H / scale_ref
    pts = openpose_points(k)
    for i, (a, b) in enumerate(OP_LIMBS):
        p, q = pts[a - 1], pts[b - 1]
        if p is None or q is None:
            continue
        (x1, y1), (x2, y2) = p, q
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        L, ang = math.hypot(x2 - x1, y2 - y1) / 2, math.atan2(y2 - y1, x2 - x1)
        poly = [(mx + L * math.cos(t) * math.cos(ang) - stick * math.sin(t) * math.sin(ang),
                 my + L * math.cos(t) * math.sin(ang) + stick * math.sin(t) * math.cos(ang))
                for t in (j * 2 * math.pi / 36 for j in range(36))]
        d.polygon(poly, fill=tuple(int(c * 0.6) for c in OP_COLORS[i]))
    for i, p in enumerate(pts):
        if p is not None:
            d.ellipse([p[0] - radius, p[1] - radius, p[0] + radius, p[1] + radius], fill=OP_COLORS[i])
    return img


def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def contact_sheet(cat, entries, path):
    tile_w, tile_h, ph, cols = 320, 270, 230, 5
    rows = max(1, math.ceil(len(entries) / cols))
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h + 50), (24, 24, 24))
    d = ImageDraw.Draw(sheet)
    d.text((10, 12), f"{cat}: {len(entries)} candidates (keep {N_FINAL})", fill=(240, 240, 240), font=font(24))
    f = font(15)
    for n, e in enumerate(entries):
        X, Y = (n % cols) * tile_w, (n // cols) * tile_h + 50
        k = np.array(e["coco_keypoints"], dtype=float).reshape(17, 3)
        photo = DATA / e["coco_split"] / e["coco_file"]
        if photo.exists():   # crop around the person, ground-truth skeleton on top
            im = Image.open(photo).convert("RGB")
            x, y, w, h = e["coco_bbox"]; m = 0.1 * max(w, h)
            box = tuple(int(v) for v in (max(0, x - m), max(0, y - m), min(im.width, x + w + m), min(im.height, y + h + m)))
            crop = im.crop(box); sc = ph / crop.height
            crop = crop.resize((max(1, int(crop.width * sc)), ph))
            kk = k.copy(); kk[:, 0] = (k[:, 0] - box[0]) * sc; kk[:, 1] = (k[:, 1] - box[1]) * sc
            ov = draw_openpose(kk, crop.width, crop.height, scale_ref=crop.height * 3)
            crop = Image.composite(ov, crop, ov.convert("L").point(lambda v: 255 if v > 0 else 0))
            crop.thumbnail((tile_w - ph * 2 // 3 - 18, ph))
            sheet.paste(crop, (X + 6, Y + 6))
        else:
            d.text((X + 14, Y + 100), "photo not\ndownloaded", fill=(150, 150, 150), font=f)
        sk = Image.open(CAND / "sd15_512x768" / f'{e["name"]}.png').resize((ph * 2 // 3, ph))
        sheet.paste(sk, (X + tile_w - ph * 2 // 3 - 6, Y + 6))
        d.text((X + 8, Y + ph + 12), f'{e["name"]}   ({e["coco_split"]}, ann {e["coco_ann_id"]})',
               fill=(230, 230, 230), font=f)
    sheet.save(path)


def make_candidates(no_photos):
    pools = {"val": pools_for("val", load_split("val"))}
    print("val2017 pool: " + ", ".join(f"{c} {len(pools['val'][c])}" for c in CATEGORIES))
    short = [c for c in CATEGORIES if len(pools["val"][c]) < N_CANDIDATES]
    if short:
        print(f"Too few in val2017 for {', '.join(short)}: topping up from train2017 (large file, takes a minute)")
        pools["train"] = pools_for("train", load_split("train"))
        print("train2017 pool: " + ", ".join(f"{c} {len(pools['train'][c])}" for c in CATEGORIES))

    if CAND.exists():
        shutil.rmtree(CAND)
    entries = []
    for c in CATEGORIES:
        picked = pick_typical_and_varied(pools["val"][c], N_CANDIDATES)
        if len(picked) < N_CANDIDATES and "train" in pools:
            picked += pick_typical_and_varied(pools["train"][c], N_CANDIDATES - len(picked))
        if len(picked) < N_CANDIDATES:
            print(f"  warning: only {len(picked)} '{c}' candidates")
        for j, (a, img, k, split) in enumerate(picked, start=1):
            e = {"name": f"{c}_{j:02d}", "category": c, "coco_split": f"{split}2017", "coco_image_id": img["id"],
                 "coco_ann_id": a["id"], "coco_file": img["file_name"], "coco_url": img.get("coco_url", ""),
                 "coco_bbox": a["bbox"], "coco_area": a["area"], "coco_keypoints": a["keypoints"], "canvas": {}}
            for name, (W, H) in CANVASES.items():
                s, tx, ty = fit_transform(k, W, H)
                kt = transform(k, s, tx, ty)
                folder = CAND / f"{name}_{W}x{H}"; folder.mkdir(parents=True, exist_ok=True)
                draw_openpose(kt, W, H).save(folder / f'{e["name"]}.png')
                x, y, w, h = a["bbox"]
                e["canvas"][name] = {"width": W, "height": H, "scale": s, "offset": [tx, ty],
                                     "keypoints": [round(float(v), 2) for v in kt.ravel()],
                                     "bbox": [x * s + tx, y * s + ty, w * s, h * s],
                                     "area": a["area"] * s * s}                                # OKS
            entries.append(e)
    (CAND / "candidates.json").write_text(json.dumps({"poses": entries}, indent=1), encoding="utf-8")

    if not no_photos:
        todo = [e for e in entries if e["coco_url"] and not (DATA / e["coco_split"] / e["coco_file"]).exists()]
        if todo:
            print(f"Downloading {len(todo)} original photos -> {DATA}")
        for e in todo:
            try:
                download(e["coco_url"], DATA / e["coco_split"] / e["coco_file"])
            except Exception as err:
                print(f"    could not download {e['coco_file']}: {err}")
    for c in CATEGORIES:
        contact_sheet(c, [e for e in entries if e["category"] == c], CAND / f"contact_{c}.png")

    sel = OUT / "selection.txt"
    if sel.exists():
        print(f"Kept your existing {sel.name}; delete it to get a fresh list of all candidates.")
    else:
        lines = [f"# Keep {N_FINAL} per category: delete the other lines (or put # in front), then run",
                 "#   .venv\\Scripts\\python evaluation\\pose_set_step2.py",
                 "# Look at candidates/contact_<category>.png to choose."]
        for c in CATEGORIES:
            lines += ["", f"# {c}"] + [e["name"] for e in entries if e["category"] == c]
        sel.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Done: {len(entries)} candidates in {CAND}\nNext: edit {sel} ({N_FINAL} per category), then run evaluation\\pose_set_step2.py.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    make_candidates(False)


if __name__ == "__main__":
    main()
