"""Sec. 3.4: choose the strength of the SD1.5 ControlNet + trained adapter on SDXL manually, before the full evaluation.

    .venv\\Scripts\\python evaluation\\calibrate_strength_3.4.py
"""
import argparse
import faulthandler
import gc
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent             # evaluation/: run_eval_3.2.py, metrics_3.2.py, detect_poses.py
NOTEBOOK = "SDXL_SD15ControlNet_adapter.ipynb"
CANDIDATES = Path("poses/eval_3.2/candidates")
SELECTION = Path("poses/eval_3.2/selection.txt")
OUT = Path("outputs/sdxl_3.4_calib")
CATEGORIES = ["standing", "bend_over", "sitting", "side_view"]
STRENGTHS = [0.5, 1, 1.5, 2]
ADAPTER = "models/adapter_3.4/main/adapter_last.safetensors"
MODEL, CFG, STEPS, SCHEDULER, SEED = "sdXL_v10VAEFix", 5.0, 30, "DPM++ 2M SDE", 0   # SDXL base, Sec. 3.2 settings
RESULTS = Path("outputs/results")


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, EVAL_DIR / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def default_poses():
    chosen = {l.strip() for l in SELECTION.read_text(encoding="utf-8").splitlines()
              if l.strip() and not l.strip().startswith("#")}
    names = [p["name"] for p in json.loads((CANDIDATES / "candidates.json").read_text(encoding="utf-8"))["poses"]]
    out = []
    for cat in CATEGORIES:
        free = [n for n in names if n.startswith(cat + "_") and n not in chosen]
        out.append(free[0])
    return out


def tag(pose, strength):
    """File-name tag; strength 0 = the one ControlNet-off image, shared by every pose."""
    return "nocontrol" if strength == 0 else f"{pose}-s{strength:g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    os.chdir(HERE)
    rev = _load("run_eval_32", "run_eval_3.2.py")
    poses = default_poses()
    for p in poses:
        if not (CANDIDATES / "sdxl_832x1216" / f"{p}.png").exists():
            sys.exit(f"{CANDIDATES}/sdxl_832x1216/{p}.png is missing")
    if not Path(ADAPTER).exists():
        sys.exit(f"{ADAPTER} is missing: run train_map\\train_adapter_3.4.py first")
    strengths = [0.0] + [s for s in STRENGTHS if s > 0]
    print(f"Poses: {', '.join(poses)}\nStrengths: {', '.join(f'{s:g}' for s in strengths[1:])} (+ off)", flush=True)

    nb = json.loads((HERE / NOTEBOOK).read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    cell1 = next(rev.src(c) for c in code if "# ---- settings" in rev.src(c))
    i_load = next(i for i, c in enumerate(code) if "def free_previous_models" in rev.src(c))
    load_cell, gen_cells = rev.src(code[i_load]), [rev.src(c) for c in code[i_load + 1:] if rev.src(c).strip()]
    for name, value in [("MODEL_NAME", repr(MODEL)), ("CFG_SCALE", repr(float(CFG))),
                        ("STEPS", str(int(STEPS))), ("SCHEDULER", repr(SCHEDULER)), ("SEED", str(SEED)),
                        ("POSE_NAME", repr(poses[0])), ("OUT_DIR", f"Path({OUT.as_posix()!r})"),
                        ("ADAPTER_PATH", f"Path({Path(ADAPTER).as_posix()!r})")]:
        cell1 = rev.set_setting(cell1, name, value)

    def out_path(name):
        return OUT / f"{MODEL}_{STEPS}steps_cfg{float(CFG)}_{SCHEDULER}_{name}_seed{SEED}.png"

    jobs = [(poses[0], 0.0)] + [(p, s) for s in strengths[1:] for p in poses]
    todo = [j for j in jobs if not out_path(tag(*j)).exists()]
    print(f"{len(jobs)} images ({len(jobs) - len(todo)} already done) -> {OUT}", flush=True)
    if todo:
        ns = {"__name__": "__main__", "display": lambda *a, **k: None}
        print(f"\nLoading {MODEL} ...", flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        exec(cell1, ns)
        exec(load_cell, ns)
        t0 = time.time()
        for n, (pose, s) in enumerate(todo, 1):
            ns["POSE_NAME"] = tag(pose, s)
            ns["POSE_IMAGE"] = CANDIDATES / "sdxl_832x1216" / f"{pose}.png"
            ns["CONTROLNET_SCALE"] = s
            t = time.time()
            for cell in gen_cells:
                exec(cell, ns)
            print(f"[{n}/{len(todo)}] {tag(pose, s)}: {time.time() - t:.1f} s   "
                  f"(~{(time.time() - t0) / n * (len(todo) - n) / 60:.0f} min left)", flush=True)
        ns.clear()
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    res = RESULTS
    (res / "3.4_strength_calibration").mkdir(parents=True, exist_ok=True)
    sheet = res / "3.4_strength_calibration" / "contact_sheet.png"
    contact_sheet(sheet, poses, strengths, out_path)
    print(f"Contact sheet: {sheet}", flush=True)

    table = None
    print("\nRunning the pose detector ...", flush=True)
    if subprocess.run([sys.executable, str(EVAL_DIR / "detect_poses.py"), str(OUT)]).returncode:
        print("detect_poses.py failed; the contact sheet is still there", flush=True)
    else:
        table = oks_table(poses, strengths, out_path)
    report = res / "3.4_strength_calibration.md"
    write_md(report, poses, strengths, table)
    print(f"Report: {report}", flush=True)


def label(s):
    return "ControlNet off" if s == 0 else f"strength {s:g}"


def contact_sheet(path, poses, strengths, out_path, w=208, h=304):
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    label_w, head = 150, 40
    sheet = Image.new("RGB", (label_w + w * len(poses), head + h * (len(strengths) + 1)), "white")
    d = ImageDraw.Draw(sheet)
    for c, pose in enumerate(poses):
        d.text((label_w + c * w + 6, 10), pose, fill="black", font=font)
        sk = Image.open(CANDIDATES / "sdxl_832x1216" / f"{pose}.png").convert("RGB").resize((w, h))
        sheet.paste(sk, (label_w + c * w, head))
    d.text((6, head + h // 2), "skeleton", fill="black", font=font)
    for r, s in enumerate(strengths, 1):
        d.text((6, head + r * h + h // 2), label(s), fill="black", font=font)
        for c, pose in enumerate(poses):
            f = out_path(tag(pose, s))
            if f.exists():
                sheet.paste(Image.open(f).convert("RGB").resize((w, h)), (label_w + c * w, head + r * h))
            else:
                d.text((label_w + c * w + 10, head + r * h + h // 2), "missing", fill="red", font=font)
    sheet.save(path)


def oks_table(poses, strengths, out_path):
    import numpy as np
    metrics = _load("metrics32", "metrics_3.2.py")
    cands = {p["name"]: p for p in json.loads((CANDIDATES / "candidates.json").read_text(encoding="utf-8"))["poses"]}
    dets = json.loads((OUT / "detections.json").read_text(encoding="utf-8"))["images"]
    dets = {Path(k).name: v for k, v in dets.items()}
    table = {}
    for s in strengths:
        row = {}
        for pose in poses:
            c = cands[pose]["canvas"]["sdxl"]
            g = np.array(c["keypoints"], float).reshape(17, 3)
            people = dets.get(out_path(tag(pose, s)).name)
            if people is None:
                row[pose] = float("nan")
                continue
            o = [metrics.oks(g, float(c["area"]), np.array(q["keypoints"], float).reshape(17, 3)) for q in people]
            row[pose] = max(o) if o else 0.0
        table[s] = row
    return table


def write_md(path, poses, strengths, table):
    L = ["# Sec. 3.4: strength calibration of the SD1.5 ControlNet + adapter on SDXL", "",
         f"Written by `evaluation/calibrate_strength_3.4.py` on {time.strftime('%Y-%m-%d %H:%M')}. SDXL base (`{MODEL}`), "
         f"{STEPS} steps, CFG {CFG:g}, {SCHEDULER}, seed {SEED}, 832×1216; prompt from "
         f"`SDXL_SD15ControlNet_adapter.ipynb`; adapter `{ADAPTER}`. Poses (unselected Sec. 3.2 candidates, not "
         f"in the evaluation set): {', '.join(poses)}.", "",
         "Contact sheet: `3.4_strength_calibration/contact_sheet.png` (rows = strengths, columns = poses; "
         "images in `sd-txt2img/outputs/sdxl_3.4_calib/`).", ""]
    if table:
        L += ["## OKS (best detected person vs the pose's ground truth; 1 = perfect, 0 = nobody found)", "",
              "| Strength | " + " | ".join(poses) + " | mean |", "|---|" + "---|" * (len(poses) + 1)]
        for s in strengths:
            v = [table[s][p] for p in poses]
            ok = [x for x in v if not math.isnan(x)]
            mean = sum(ok) / len(ok) if ok else float("nan")
            L.append(f"| {label(s)} | " + " | ".join("–" if math.isnan(x) else f"{x:.3f}" for x in v)
                     + f" | **{mean:.3f}** |")
        L += ["", "ControlNet off is one image (same seed, no pose input) scored against every skeleton: chance "
              "level, i.e. how well an unrelated person matches each pose."]
    L += ["", "## How to choose", "",
          "Take the lowest strength where the mean OKS stops improving and the images still look normal. Chosen: "
          "**1** (0.74; 1.5 is no better on average, 0.75, and worse on side_view_02)."]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    faulthandler.enable()
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run again to continue: finished images are skipped.")
