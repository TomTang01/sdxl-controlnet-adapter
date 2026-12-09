"""Sec. 3.4 metrics: metrics_3.2.py. The only change is the new metric recovery, the example sheets, and the output location. Marked "new (3.4)"

Run from the sd-txt2img folder:

  .venv\\Scripts\\python evaluation\\metrics_3.4.py
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
POSES_JSON = HERE / "poses" / "eval_3.2" / "poses.json"
OUTPUTS = HERE / "outputs"
RESULTS = OUTPUTS / "results"
OUT_DIR = RESULTS / "3.4_eval"
REPORT = RESULTS / "3.4_eval.md"
CLIP_REPO = "openai/clip-vit-base-patch16"
CLIP_DIR = HERE / "models" / "clip" / "clip-vit-base-patch16"

FAMILIES = {"sdxl": dict(canvas="sdxl", base="sdXL_v10VAEFix", label="SDXL OpenPose ControlNet (xinsir)"),
            "sdxl_3.4/adapter_s1": dict(canvas="sdxl", base="sdXL_v10VAEFix",
                                        label="SD1.5 OpenPose ControlNet + adapter, strength 1")}
OFF_FROM = {"sdxl_3.4/adapter_s1": "sdxl"}   # new (3.4): the adapter has no off images
XINSIR, ADAPTER = "sdxl", "sdxl_3.4/adapter_s1"   # new (3.4): recovery = (ADAPTER - off) / (XINSIR - off)
CLIP_PROMPT = "photo of knight, helmet, armor"     # CUSTOM in the notebooks

SIGMAS = np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89]) / 10
THRS = np.linspace(.5, .95, 10)                     # OKS / similarity thresholds for AP
REC_THRS = np.linspace(0, 1, 101)                   # COCO's 101 recall points
MAX_DETS = 20                                       # COCO keypoint maxDets
PARTS = {"head": [0, 1, 2, 3, 4], "torso": [5, 6, 11, 12], "arms": [7, 8, 9, 10], "legs": [13, 14, 15, 16]}
PCK_ALPHA = 0.2
CLEAR_SCORE, CLEAR_HEIGHT = 0.5, 0.25
TRANSFER_METRICS = ["AP", "AP50", "OKS"]
BOOTSTRAP = 2000                                    # bootstrap resamples for the CIs


# 1.metrics for similarity between one skeleton and one person

def oks(g, area, d):
    vis = g[:, 2] > 0
    d2 = ((g[:, :2] - d[:, :2]) ** 2).sum(1)
    e = d2 / (2 * (2 * SIGMAS) ** 2 * (area + np.spacing(1)))
    return float(np.exp(-e[vis]).mean())


def cosine_similarity(g, d, humansd_typo=False):
    vis = g[:, 2] > 0
    s = SIGMAS[vis]
    xg, yg, xd, yd = g[vis, 0] / s, g[vis, 1] / s, d[vis, 0] / s, d[vis, 1] / s

    def minmax(v):
        r = v.max() - v.min()
        return (v - v.min()) / r if r > 0 else np.zeros_like(v)

    def norm(v):
        return np.sqrt((v ** 2).sum())

    xg, yg, xd, yd = minmax(xg), minmax(yg), minmax(xd), minmax(yd)
    if min(norm(xg), norm(yg), norm(xd), norm(yd)) == 0:
        return 0.0
    xg, yg = xg / norm(xg), yg / norm(yg)
    xd_n = xd / norm(xd)
    yd_n = (xd_n if humansd_typo else yd) / norm(yd)
    gv, dv = np.concatenate([xg, yg]), np.concatenate([xd_n, yd_n])
    return float(gv @ dv / (np.linalg.norm(gv) * np.linalg.norm(dv)))


def first_match(sim):
    tp = np.zeros((len(THRS), len(sim)), bool)
    for ti, t in enumerate(THRS):
        hit = np.nonzero(sim >= min(t, 1 - 1e-10))[0]
        if len(hit):
            tp[ti, hit[0]] = True
    return tp


def average_precision(items, key):
    n_gt = len(items)
    if n_gt == 0:
        return np.full(len(THRS), np.nan)
    scores = np.concatenate([it["scores"] for it in items])
    if len(scores) == 0:
        return np.zeros(len(THRS))
    tp = np.concatenate([it[key] for it in items], axis=1)[:, np.argsort(-scores, kind="mergesort")]
    tps, fps = np.cumsum(tp, 1), np.cumsum(~tp, 1)
    rc, pr = tps / n_gt, tps / (tps + fps + np.spacing(1))
    pr = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
    ap = np.zeros(len(THRS))
    for t in range(len(THRS)):
        idx = np.searchsorted(rc[t], REC_THRS, side="left")
        ap[t] = np.where(idx < len(rc[t]), pr[t, np.minimum(idx, len(rc[t]) - 1)], 0.0).mean()
    return ap


# 2. load

def load_poses():
    meta = json.loads(POSES_JSON.read_text(encoding="utf-8"))
    return meta, {p["name"]: p for p in meta["poses"]}


def parse_name(fname, pose_names):
    alt = "|".join(re.escape(n) for n in sorted(pose_names, key=len, reverse=True))
    m = re.fullmatch(rf"(?P<model>.+)_(?P<steps>\d+)steps_cfg(?P<cfg>[\d.]+)_(?P<sched>.+)_(?P<pose>{alt}|nocontrol)"
                     rf"_seed(?P<seed>\d+)\.png", Path(fname).name)
    return m.groupdict() if m else None


def load_family(family, poses):
    """
    Requiremets: run evaluation\detect_poses.py outputs\family first.
    run evaluation\detect_poses.py first.
    """
    det_file = OUTPUTS / family / "detections.json"

    dets = json.loads(det_file.read_text(encoding="utf-8"))["images"]
    folder_pngs = {p.name for p in (OUTPUTS / family).glob("*.png") if not p.stem.endswith("_pose")}
    missing = folder_pngs - {Path(k).name for k in dets}

    canvas = FAMILIES[family]["canvas"]
    height = next(iter(poses.values()))["canvas"][canvas]["height"]
    images, skipped = [], []
    for rel, people in dets.items():
        info = parse_name(rel, poses)
        if info is None:
            skipped.append(rel)
            continue
        people = sorted(people, key=lambda q: -q["score"])[:MAX_DETS]
        images.append(dict(
            family=family, file=rel, model=info["model"],
            settings=f'{info["steps"]} steps, CFG {float(info["cfg"]):g}, {info["sched"]}',
            pose=info["pose"], seed=int(info["seed"]),
            cond="off" if info["pose"] == "nocontrol" else "on",
            scores=np.array([q["score"] for q in people], float),
            kps=[np.array(q["keypoints"], float).reshape(17, 3) for q in people],
            n_people=len(people),
            n_clear=sum(q["score"] >= CLEAR_SCORE and q["bbox"][3] >= CLEAR_HEIGHT * height for q in people)))

    settings = defaultdict(set)
    for im in images:
        settings[im["model"]].add(im["settings"])
    for model, s in settings.items():
        if len(s) > 1:
            sys.exit(f"{family}/{model} has images with different settings ({'; '.join(sorted(s))}). "
                     f"Move the extra run out of outputs/{family} first.")
    if FAMILIES[family]["base"] not in settings:
        sys.exit(f"{family}: base model {FAMILIES[family]['base']} has no images")
    return images


def make_items(images, poses, family):
    """One eval item per (image, skeleton) comparison."""
    canvas = FAMILIES[family]["canvas"]
    items = []
    for im in images:
        targets = list(poses) if im["cond"] == "off" else [im["pose"]]
        for name in targets:
            p = poses[name]
            c = p["canvas"][canvas]
            g = np.array(c["keypoints"], float).reshape(17, 3)
            area = float(c["area"])
            o = np.array([oks(g, area, d) for d in im["kps"]])
            cs = np.array([cosine_similarity(g, d) for d in im["kps"]])
            it = dict(image=im, pose=name, category=p["category"], scores=im["scores"],
                      tp_oks=first_match(o), tp_cos=first_match(cs),
                      oks=float(o.max()) if len(o) else 0.0, cos=float(cs.max()) if len(cs) else 0.0)

            # PCK with the best-OKS person
            vis = g[:, 2] > 0
            torso = np.linalg.norm(g[5, :2] - g[12, :2])
            if len(o):
                d = im["kps"][int(o.argmax())]
                hit = (np.linalg.norm(d[:, :2] - g[:, :2], axis=1) <= PCK_ALPHA * torso) & vis
            else:
                hit = np.zeros(17, bool)
            for part, idx in PARTS.items():
                it[f"pck_hit_{part}"] = int(hit[idx].sum())
                it[f"pck_n_{part}"] = int(vis[idx].sum())
            items.append(it)
    return items


# 3. metrics over a set of items / images

def item_metrics(items):
    if not items:
        return {}
    ap, cap = average_precision(items, "tp_oks"), average_precision(items, "tp_cos")
    out = dict(AP=ap.mean(), AP50=ap[0], AP75=ap[5], CAP=cap.mean(), CAP50=cap[0],
               OKS=float(np.mean([it["oks"] for it in items])))
    hits_all = n_all = 0
    for part in PARTS:
        h, n = sum(it[f"pck_hit_{part}"] for it in items), sum(it[f"pck_n_{part}"] for it in items)
        out[f"PCK_{part}"] = h / n if n else np.nan
        hits_all, n_all = hits_all + h, n_all + n
    out["PCK"] = hits_all / n_all if n_all else np.nan
    return out


def image_metrics(images, clip):
    out = dict(images=len(images),
               PCE=float(np.mean([abs(1 - im["n_clear"]) for im in images])),
               det_rate=float(np.mean([im["n_people"] > 0 for im in images])))
    if clip is not None:
        out["CLIPSIM"] = float(np.mean([clip[(im["family"], im["file"])] for im in images]))
    return out


def quick_metric(items, metric):
    """One transfer metric, the fast way (bootstrap inner loop)."""
    if metric == "OKS":
        return float(np.mean([it["oks"] for it in items]))
    ap = average_precision(items, "tp_oks")
    return ap[0] if metric == "AP50" else ap.mean()


def bootstrap(by_model, pose_names, base, n_boot, seed=0):
    """Resample whole poses (with replacement) n_boot times; return {(model, cond, metric): array of n_boot values}.
    by_model[(model, cond)] = {pose: [items]}."""
    rng = np.random.default_rng(seed)
    out = defaultdict(lambda: np.empty(n_boot))
    names = np.array(pose_names)
    for b in range(n_boot):
        sample = names[rng.integers(0, len(names), len(names))]
        for key, per_pose in by_model.items():
            items = [it for p in sample for it in per_pose.get(p, [])]
            for metric in TRANSFER_METRICS:
                out[key + (metric,)][b] = quick_metric(items, metric) if items else np.nan
    return out


# 4. CLIPSIM

def clip_scores(all_images, prompt, cache_file):
    cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    cache = cache.get(prompt, {})
    todo = [im for im in all_images if f'{im["family"]}/{im["file"]}' not in cache]
    if todo:
        import torch
        from PIL import Image
        from transformers import CLIPModel, CLIPProcessor
        if not (CLIP_DIR / "config.json").exists():
            from huggingface_hub import snapshot_download
            snapshot_download(CLIP_REPO, local_dir=CLIP_DIR, allow_patterns=["*.json", "*.txt", "model.safetensors"])
            if not (CLIP_DIR / "model.safetensors").exists():
                snapshot_download(CLIP_REPO, local_dir=CLIP_DIR, allow_patterns=["pytorch_model.bin"])
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = CLIPModel.from_pretrained(CLIP_DIR).to(device).eval()
        proc = CLIPProcessor.from_pretrained(CLIP_DIR)
        print(f"  CLIPSIM for {len(todo)} images on {device}")
        with torch.no_grad():
            for i in range(0, len(todo), 16):
                batch = todo[i:i + 16]
                pics = [Image.open(OUTPUTS / im["family"] / im["file"]).convert("RGB") for im in batch]
                inp = proc(text=[prompt], images=pics, return_tensors="pt", padding=True).to(device)
                out = model(**inp)
                img = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
                txt = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
                score = (100 * (img @ txt.T)[:, 0]).clamp(min=0)
                for im, s in zip(batch, score.tolist()):
                    cache[f'{im["family"]}/{im["file"]}'] = round(s, 4)
                if (i // 16) % 10 == 0:
                    print(f"    {min(i + 16, len(todo))}/{len(todo)}", flush=True)
        full = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
        full[prompt] = cache
        cache_file.write_text(json.dumps(full, indent=1), encoding="utf-8")
    return {(im["family"], im["file"]): cache[f'{im["family"]}/{im["file"]}'] for im in all_images}


# 5. output

def fmt(v, d=3):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def write_csv(path, rows):
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def ink(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors="#666666", length=0)
    ax.xaxis.grid(True, color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)


def make_plots(summary, transfer, model_order):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib is not installed: skipping plots (.venv\\Scripts\\python -m pip install matplotlib)")
        return []
    plt.rcParams.update({"font.size": 10, "text.color": "#191919", "axes.labelcolor": "#666666",
                         "axes.titlesize": 11, "axes.titleweight": "bold"})
    BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
    fams = [f for f in FAMILIES if f in model_order]
    written = []

    # transfer ratio
    fig, axes = plt.subplots(len(fams), 1, figsize=(8, 2.9 * len(fams)), squeeze=False)
    for ax, fam in zip(axes[:, 0], fams):
        rows = [r for r in transfer if r["family"] == fam and r["metric"] == "AP"]
        ys = np.arange(len(rows))[::-1]
        for y, r in zip(ys, rows):
            if not np.isnan(r["ci_low"]):
                ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=BLUE, lw=2, solid_capstyle="round")
            ax.plot(r["transfer"], y, "o", color=BLUE, ms=8, mec="white", mew=2)
            x_lab = r["ci_high"] if not np.isnan(r["ci_high"]) else r["transfer"]
            ax.annotate(fmt(r["transfer"], 2), (x_lab, y), xytext=(6, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=9, color="#191919")
        ax.axvline(1, color=GRAY, lw=1, ls="--")
        ax.axvline(0, color="#c2c2c2", lw=1)
        ax.set_yticks(ys, [r["model"] for r in rows])
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.set_xlabel("transfer ratio (1 = as much control as the base)")
        ax.set_title(f'{FAMILIES[fam]["label"]}: ControlNet transfer ratio (AP) with 95% CI', loc="left", wrap=True)
        ink(ax)
    fig.tight_layout()
    written.append(OUT_DIR / "transfer_ap.png")
    fig.savefig(written[-1], dpi=160)
    plt.close(fig)

    # AP
    fig, axes = plt.subplots(len(fams), 1, figsize=(8, 3.1 * len(fams)), squeeze=False)
    for ax, fam in zip(axes[:, 0], fams):
        models = model_order[fam]
        ys = np.arange(len(models))[::-1]
        for y, m in zip(ys, models):
            on = summary[(fam, m, "on")]["AP"]
            off = summary[(fam, m, "off")]["AP"]
            ax.plot([off, on], [y, y], color="#c2c2c2", lw=2, zorder=1)
            ax.plot(off, y, "o", color=ORANGE, ms=8, mec="white", mew=2, zorder=2, label="ControlNet off")
            ax.plot(on, y, "o", color=BLUE, ms=8, mec="white", mew=2, zorder=2, label="ControlNet on")
        ax.set_yticks(ys, models)
        ax.set_xlim(-0.03, 1)
        ax.set_xlabel("keypoint AP (OKS .50:.95)")
        ax.set_title(f'{FAMILIES[fam]["label"]}: keypoint AP, ControlNet off vs on', loc="left", wrap=True)
        h, l = ax.get_legend_handles_labels()
        ax.legend(h[:2], l[:2], frameon=False, loc="lower left", bbox_to_anchor=(1.0, 0.0), fontsize=9,
                  labelcolor="#666666")
        ink(ax)
    fig.tight_layout()
    written.append(OUT_DIR / "ap_on_off.png")
    fig.savefig(written[-1], dpi=160)
    plt.close(fig)

    # PCK
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    fig, axes = plt.subplots(len(fams), 1, figsize=(7, 3.1 * len(fams)), squeeze=False)
    for ax, fam in zip(axes[:, 0], fams):
        models = model_order[fam]
        grid = np.array([[summary[(fam, m, "on")][f"PCK_{p}"] for p in PARTS] for m in models])
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                ax.text(j, i, fmt(grid[i, j], 2), ha="center", va="center", fontsize=9,
                        color="white" if grid[i, j] > 0.55 else "#191919")
        ax.set_xticks(range(len(PARTS)), list(PARTS))
        ax.set_yticks(range(len(models)), models)
        ax.set_title(f'{FAMILIES[fam]["label"]}: PCK@0.2 by body part (ControlNet on)', loc="left", wrap=True)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(colors="#666666", length=0)
    fig.tight_layout()
    written.append(OUT_DIR / "pck_parts.png")
    fig.savefig(written[-1], dpi=160)
    plt.close(fig)
    return written


# 6. new (3.4): example sheets

def _font(size=18):
    from PIL import ImageFont
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _paste(sheet, d, f, box, w, h, font):
    from PIL import Image
    if f is not None and Path(f).exists():
        sheet.paste(Image.open(f).convert("RGB").resize((w, h)), box)
    else:
        d.text((box[0] + 10, box[1] + h // 2), "missing", fill="red", font=font)


def short(model):
    return "SDXL base" if model == FAMILIES[ADAPTER]["base"] else model.split("_")[0].replace("(civitai)", "")


def on_image(images, fam, model, pose, seed=0):
    im = next((im for im in images[fam] if im["model"] == model and im["pose"] == pose and im["seed"] == seed), None)
    return OUTPUTS / im["family"] / im["file"] if im else None


def examples_base(images, meta, path, w=208, h=304):
    """SDXL base, seed 0, first two poses of each category: skeleton | xinsir | adapter."""
    from PIL import Image, ImageDraw
    font, base = _font(), FAMILIES[ADAPTER]["base"]
    skel = HERE / meta["image_dirs"][FAMILIES[ADAPTER]["canvas"]]
    picks = [n for cat in meta["categories"] for n in [p["name"] for p in meta["poses"] if p["category"] == cat][:2]]
    cols = [("skeleton", None), ("xinsir (SDXL)", XINSIR), (ADAPTER.split("/")[-1], ADAPTER)]
    head = 34
    sheet = Image.new("RGB", (w * len(cols), head + h * len(picks)), "white")
    d = ImageDraw.Draw(sheet)
    for j, (name, _) in enumerate(cols):
        d.text((j * w + 6, 8), name, fill="black", font=font)
    for i, pose in enumerate(picks):
        for j, (name, fam) in enumerate(cols):
            f = skel / f"{pose}.png" if fam is None else on_image(images, fam, base, pose)
            _paste(sheet, d, f, (j * w, head + i * h), w, h, font)
    sheet.save(path)
    return path


def examples_finetunes(images, meta, models, path, w=140, h=205):
    """Seed 0, the first pose of each category; rows = models, each pose as xinsir | adapter."""
    from PIL import Image, ImageDraw
    font, small = _font(16), _font(13)
    skel = HERE / meta["image_dirs"][FAMILIES[ADAPTER]["canvas"]]
    picks = [next(p["name"] for p in meta["poses"] if p["category"] == cat) for cat in meta["categories"]]
    label_w, head = 150, 48
    sheet = Image.new("RGB", (label_w + 2 * w * len(picks), head + h * (len(models) + 1)), "white")
    d = ImageDraw.Draw(sheet)
    for j, pose in enumerate(picks):
        x = label_w + 2 * j * w
        d.text((x + 6, 6), pose, fill="black", font=font)
        d.text((x + 6, 26), "xinsir", fill="black", font=small)
        d.text((x + w + 6, 26), ADAPTER.split("/")[-1], fill="black", font=small)
        _paste(sheet, d, skel / f"{pose}.png", (x + w // 2, head), w, h, font)
    d.text((6, head + h // 2), "skeleton", fill="black", font=font)
    for i, m in enumerate(models, 1):
        d.multiline_text((6, head + i * h + h // 2 - 20), "\n".join(short(m)[k:k + 16] for k in range(0, len(short(m)), 16)),
                         fill="black", font=small)
        for j, pose in enumerate(picks):
            x = label_w + 2 * j * w
            _paste(sheet, d, on_image(images, XINSIR, m, pose), (x, head + i * h), w, h, font)
            _paste(sheet, d, on_image(images, ADAPTER, m, pose), (x + w, head + i * h), w, h, font)
    sheet.save(path)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()

    meta, poses = load_poses()
    pose_names = [p["name"] for p in meta["poses"]]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fams, images, items = [], {}, {}
    for fam in FAMILIES:
        ims = load_family(fam, poses)
        if ims is None:
            continue
        if fam in OFF_FROM:                                                                                         # new (3.4)
            ims += [im for im in load_family(OFF_FROM[fam], poses) if im["cond"] == "off"]
        fams.append(fam)
        images[fam] = ims
        items[fam] = make_items(ims, poses, fam)
        n_on = sum(im["cond"] == "on" for im in ims)
        print(f"{fam}: {len(ims)} images ({n_on} ControlNet on, {len(ims) - n_on} off), "
              f"{len({im['model'] for im in ims})} models")
    if not fams:
        sys.exit("nothing to score")

    clip = clip_scores([im for f in fams for im in images[f]], CLIP_PROMPT, OUT_DIR / "clipsim_cache.json")

    model_order, summary, summary_rows, cat_rows, transfer_rows, item_rows = {}, {}, [], [], [], []
    boots = {}                                                                                                      # new (3.4) for recovery
    for fam in fams:
        base = FAMILIES[fam]["base"]
        models = sorted({im["model"] for im in images[fam]}, key=lambda m: (m != base, m.lower()))
        model_order[fam] = models
        settings = {im["model"]: im["settings"] for im in images[fam]}
        for m in models:
            for cond in ("on", "off"):
                its = [it for it in items[fam] if it["image"]["model"] == m and it["image"]["cond"] == cond]
                ims = [im for im in images[fam] if im["model"] == m and im["cond"] == cond]
                if not ims:
                    print(f"  warning: {fam}/{m} has no ControlNet-{cond} images")
                    summary[(fam, m, cond)] = {}
                    continue
                if cond == "on" and len(ims) != 2 * len(pose_names):
                    print(f"  warning: {fam}/{m} has {len(ims)} ControlNet-on images (expected {2 * len(pose_names)})")
                s = {**item_metrics(its), **image_metrics(ims, clip)}
                summary[(fam, m, cond)] = s
                summary_rows.append(dict(family=fam, model=m, settings=settings[m], condition=cond,
                                         comparisons=len(its), **s))
                for cat in meta["categories"]:
                    c = item_metrics([it for it in its if it["category"] == cat])
                    cat_rows.append(dict(family=fam, model=m, condition=cond, category=cat, **c))

        # bootstrap: transfer ratios + CI for AP
        by_model = defaultdict(lambda: defaultdict(list))
        for it in items[fam]:
            by_model[(it["image"]["model"], it["image"]["cond"])][it["pose"]].append(it)
        print(f"{fam}: bootstrapping ({BOOTSTRAP} resamples of the {len(pose_names)} poses)...", flush=True)
        boot = bootstrap(by_model, pose_names, base, BOOTSTRAP)
        boots[fam] = boot                                                                                                           # new (3.4)
        for row in summary_rows:
            if row["family"] == fam:
                v = boot[(row["model"], row["condition"], "AP")]
                row["AP_ci_low"], row["AP_ci_high"] = np.nanpercentile(v, [2.5, 97.5]).tolist()
        for m in models:
            if m == base:
                continue
            for metric in TRANSFER_METRICS:
                pt = {k: summary[(fam, mm, c)].get(metric, np.nan) for k, (mm, c) in
                      dict(ft_on=(m, "on"), ft_off=(m, "off"), base_on=(base, "on"), base_off=(base, "off")).items()}
                gain_ft, gain_base = pt["ft_on"] - pt["ft_off"], pt["base_on"] - pt["base_off"]
                b_ft = boot[(m, "on", metric)] - boot[(m, "off", metric)]
                b_base = boot[(base, "on", metric)] - boot[(base, "off", metric)]
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = np.where(b_base > 0, b_ft / b_base, np.nan)
                lo, hi = np.nanpercentile(ratio, [2.5, 97.5]) if np.isfinite(ratio).any() else (np.nan, np.nan)
                transfer_rows.append(dict(
                    family=fam, model=m, metric=metric,
                    transfer=gain_ft / gain_base if gain_base > 0 else np.nan, ci_low=float(lo), ci_high=float(hi),
                    gain_ft=gain_ft, gain_base=gain_base, **pt,
                    resamples_dropped=int((b_base <= 0).sum())))

        for it in items[fam]:
            im = it["image"]
            row = dict(family=fam, model=im["model"], condition=im["cond"], pose=it["pose"],
                       category=it["category"], seed=im["seed"], file=im["file"], people=im["n_people"],
                       clear_people=im["n_clear"], best_oks=it["oks"], best_cos=it["cos"])
            for part in PARTS:
                row[f"pck_{part}"] = (it[f"pck_hit_{part}"] / it[f"pck_n_{part}"]) if it[f"pck_n_{part}"] else np.nan
            if clip is not None:
                row["clipsim"] = clip[(im["family"], im["file"])]
            item_rows.append(row)

    # new (3.4): recovery = (adapter on - off) / (xinsir on - off) on the same model, with 95% bootstrap CIs.
    # Every family's bootstrap uses the same seed, so the pose resamples are the same for adapter, xinsir and off.
    recovery_rows = []
    if XINSIR in fams and ADAPTER in fams:
        for m in model_order[ADAPTER]:
            for metric in TRANSFER_METRICS:
                keys = dict(adapter=(ADAPTER, m, "on"), xinsir=(XINSIR, m, "on"), off=(XINSIR, m, "off"))
                if not all((k[1], k[2], metric) in boots[k[0]] for k in keys.values()):
                    continue
                pt = {k: summary.get(v, {}).get(metric, np.nan) for k, v in keys.items()}
                B = lambda v: boots[v[0]][(v[1], v[2], metric)]
                gain_a, gain_x = pt["adapter"] - pt["off"], pt["xinsir"] - pt["off"]
                b_a, b_x = B(keys["adapter"]) - B(keys["off"]), B(keys["xinsir"]) - B(keys["off"])
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = np.where(b_x > 0, b_a / b_x, np.nan)
                lo, hi = np.nanpercentile(ratio, [2.5, 97.5]) if np.isfinite(ratio).any() else (np.nan, np.nan)
                recovery_rows.append(dict(
                    model=m, metric=metric, recovery=gain_a / gain_x if gain_x > 0 else np.nan,
                    ci_low=float(lo), ci_high=float(hi), gain_adapter=gain_a, gain_xinsir=gain_x, **pt,
                    resamples_dropped=int((b_x <= 0).sum())))

    write_csv(OUT_DIR / "per_image.csv", item_rows)
    write_csv(OUT_DIR / "summary.csv", summary_rows)
    write_csv(OUT_DIR / "per_category.csv", cat_rows)
    write_csv(OUT_DIR / "transfer.csv", transfer_rows)
    plots = make_plots(summary, transfer_rows, model_order)
    write_csv(OUT_DIR / "recovery.csv", recovery_rows)                                                                                  # new (3.4)
    sheets = []                                                                                                                         # new (3.4)
    if XINSIR in fams and ADAPTER in fams:
        sheets.append(examples_base(images, meta, OUT_DIR / "examples.png"))
        if len(model_order[ADAPTER]) > 1:
            sheets.append(examples_finetunes(images, meta, model_order[ADAPTER], OUT_DIR / "examples_finetunes.png"))

    # Report.md
    md = ["# Sec. 3.4 results: the SD1.5 OpenPose ControlNet on SDXL through the trained adapter", "",
          f"Generated by `sd-txt2img/evaluation/{Path(__file__).name}`; do not edit by hand (rerun the script instead). "
          "Metric definitions: the script's docstring and `plan/evaluation_plan_3.2.md` Sec. 4.", "",
          "- OKS area: COCO person area x render scale^2",
          "- CAP: HumanSD's weighted cosine similarity, with the y-coordinate typo in their code fixed",
          f"- CLIPSIM prompt: {CLIP_PROMPT!r}",
          f"- CIs: 95% bootstrap, {BOOTSTRAP} resamples of the {len(pose_names)} poses (a pose keeps its seeds)",
          "- ControlNet off: each off image is scored against all 32 skeletons", ""]
    md.insert(-1, "- ControlNet off for the adapter: the Sec. 3.2 SDXL off images (`outputs/sdxl/`)")                                   # new (3.4)
    if recovery_rows:                                                                                                                   # new (3.4)
        md += ["## Recovery", "", "(adapter's on - off gain) / (xinsir's on - off gain) on the same model; 0 = no better "
               "than ControlNet off, 1 = as good as SDXL's own OpenPose ControlNet (xinsir).", ""]
        rows = []
        for m in model_order[ADAPTER]:
            r = {t["metric"]: t for t in recovery_rows if t["model"] == m}
            if r:
                rows.append([m] + [f'{fmt(r[k]["recovery"], 2)} [{fmt(r[k]["ci_low"], 2)}, {fmt(r[k]["ci_high"], 2)}]'
                                   for k in TRANSFER_METRICS])
        md += [md_table(["Model"] + [f"{k} [95% CI]" for k in TRANSFER_METRICS], rows), ""]
    for fam in fams:
        lab, base = FAMILIES[fam]["label"], FAMILIES[fam]["base"]
        md += [f"## {lab}", "", f"Base: `{base}`.", "", "### Transfer ratio", "",
               "(fine-tune's on - off gain) / (base's on - off gain); 1 = the ControlNet controls the fine-tune as "
               "well as the base.", ""]
        rows = []
        for m in model_order[fam]:
            if m == base:
                continue
            r = {t["metric"]: t for t in transfer_rows if t["family"] == fam and t["model"] == m}
            rows.append([m] + [f'{fmt(r[k]["transfer"], 2)} [{fmt(r[k]["ci_low"], 2)}, {fmt(r[k]["ci_high"], 2)}]'
                               for k in TRANSFER_METRICS])
        md += [md_table(["Fine-tune"] + [f"{k} [95% CI]" for k in TRANSFER_METRICS], rows), ""]

        md += ["### Pose accuracy", ""]
        head = ["Model", "Settings", "ControlNet", "AP [95% CI]", "AP50", "AP75", "CAP", "CAP50", "OKS", "PCE",
                "Det. rate"] + (["CLIPSIM"] if clip is not None else [])
        rows = []
        for m in model_order[fam]:
            for cond in ("on", "off"):
                s = summary.get((fam, m, cond))
                if not s:
                    continue
                r = next(r for r in summary_rows if r["family"] == fam and r["model"] == m and r["condition"] == cond)
                rows.append([m if cond == "on" else "", r["settings"] if cond == "on" else "", cond,
                             f'{fmt(s["AP"])} [{fmt(r["AP_ci_low"])}, {fmt(r["AP_ci_high"])}]', fmt(s["AP50"]),
                             fmt(s["AP75"]), fmt(s["CAP"]), fmt(s["CAP50"]), fmt(s["OKS"]), fmt(s["PCE"], 2),
                             fmt(s["det_rate"], 2)] + ([fmt(s["CLIPSIM"], 2)] if clip is not None else []))
        md += [md_table(head, rows), ""]

        md += ["### PCK@0.2 by body part (ControlNet on)", ""]
        rows = [[m] + [fmt(summary[(fam, m, "on")].get(f"PCK_{p}"), 2) for p in list(PARTS)] +
                [fmt(summary[(fam, m, "on")].get("PCK"), 2)] for m in model_order[fam] if summary.get((fam, m, "on"))]
        md += [md_table(["Model"] + list(PARTS) + ["all"], rows), ""]

        md += ["### AP by pose category (ControlNet on)", ""]
        rows = []
        for m in model_order[fam]:
            c = {r["category"]: r for r in cat_rows if r["family"] == fam and r["model"] == m and r["condition"] == "on"}
            if c:
                rows.append([m] + [fmt(c[k].get("AP")) for k in meta["categories"]])
        md += [md_table(["Model"] + meta["categories"], rows), ""]
    if sheets:                                                                                                                          # new (3.4)
        md += ["## Examples", "", "Seed 0. SDXL base: skeleton | xinsir | adapter; fine-tunes: xinsir | adapter per pose.",
               ""] + [f"![{p.stem}]({OUT_DIR.name}/{p.name})" for p in sheets] + [""]
    if plots:
        md += ["## Plots", ""] + [f"![{p.stem}]({OUT_DIR.name}/{p.name})" for p in plots] + [""]
    md += ["## Files", "", f"`sd-txt2img/outputs/results/{OUT_DIR.name}/`: `summary.csv` (one row per model and condition), "
           "`transfer.csv` (with the on/off values behind each ratio), `per_category.csv`, "
           "`per_image.csv` (one row per image-skeleton comparison: best OKS, cosine similarity, PCK, people found).", ""]
    md.insert(-1, "`recovery.csv`: recovery with the values behind each ratio; `examples*.png`: the example sheets.")                   # new (3.4)
    REPORT.write_text("\n".join(md), encoding="utf-8")

    for fam in fams:
        print(f"\n{FAMILIES[fam]['label']}   AP on / off        transfer AP [95% CI]")
        for m in model_order[fam]:
            on, off = summary[(fam, m, "on")].get("AP", np.nan), summary[(fam, m, "off")].get("AP", np.nan)
            t = next((r for r in transfer_rows if r["family"] == fam and r["model"] == m and r["metric"] == "AP"), None)
            ts = f'{fmt(t["transfer"], 2)} [{fmt(t["ci_low"], 2)}, {fmt(t["ci_high"], 2)}]' if t else "(base)"
            print(f"  {m[:40]:40s} {fmt(on)} / {fmt(off)}   {ts}")
    if recovery_rows:                                                                                                                   # new (3.4)
        print("\nRecovery AP [95% CI] (adapter vs xinsir)")
        for r in recovery_rows:
            if r["metric"] == "AP":
                print(f'  {r["model"][:40]:40s} {fmt(r["recovery"], 2)} [{fmt(r["ci_low"], 2)}, {fmt(r["ci_high"], 2)}]')
    print(f"\n-> {REPORT}\n-> {OUT_DIR}")


if __name__ == "__main__":
    main()
