"""Generate all Sec. 3.2 evaluation images for one model in one go:
32 poses (poses/sd15_512x768 or poses/sdxl_832x1216) x seeds 0 and 1 = 64 images with the ControlNet on, plus the ControlNet-off baseline.

Run from the sd-txt2img folder. With no options it makes the SD1.5 base images with Sec. 3.2 settings:

    .venv\\Scripts\\python evaluation\\run_eval_3.2.py --family sd1.5 --model DreamShaper8_pruned --cfg 9 --steps 30 --scheduler "DPM++ SDE Karras"
"""
import argparse
import faulthandler
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
FAMILIES = {
    "sd1.5": dict(notebook="SD1.5_ControlNet.ipynb", models="models/sd1.5", poses="poses/sd15_512x768", out="outputs/sd1.5"),
    "sdxl": dict(notebook="SDXL_ControlNet.ipynb", models="models/sdxl", poses="poses/sdxl_832x1216", out="outputs/sdxl"),
}
SEEDS = [0, 1]
DEFAULTS = {
    "sd1.5": dict(model="stable-diffusion-v1-5", cfg=7.0, steps=25, scheduler="DPM++ 2M Karras"),
    "sdxl": dict(model="sdXL_v10VAEFix", cfg=5.0, steps=30, scheduler="DPM++ 2M SDE"),
}
DEFAULT_FAMILY, OFF_SEEDS = "sd1.5", 1             # OFF_SEEDS: ControlNet-off images per model (seeds 0..n-1)


def src(cell):
    return "".join(cell["source"])


def set_setting(cell1, name, value_src):
    """Replace the value of `NAME = ...` (keeping the comment); the line must exist exactly once."""
    pat = re.compile(rf"^({name}\s*=\s*)[^#\n]*?(\s*#.*)?$", flags=re.M)
    if len(pat.findall(cell1)) != 1:
        sys.exit(f"Could not find exactly one '{name} = ...' line in cell 1 of the notebook.")
    return pat.sub(lambda m: m.group(1) + value_src + (m.group(2) or ""), cell1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", choices=list(FAMILIES), default=DEFAULT_FAMILY, help=f"default {DEFAULT_FAMILY}")
    ap.add_argument("--model", help="folder name in models/sd1.5 or models/sdxl (default: the family's base model)")
    ap.add_argument("--cfg", type=float, help="default: the family's base-model setting")
    ap.add_argument("--steps", type=int, help="default: the family's base-model setting")
    ap.add_argument("--scheduler", help="default: the family's base-model setting")
    args = ap.parse_args()

    family = args.family
    F, D = FAMILIES[family], DEFAULTS[family]
    nb = json.loads((HERE / F["notebook"]).read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    cell1 = next(src(c) for c in code if "# ---- settings" in src(c))
    i_load = next(i for i, c in enumerate(code) if "def free_previous_models" in src(c))
    load_cell, gen_cells = src(code[i_load]), [src(c) for c in code[i_load + 1:] if src(c).strip()]
    schedulers = re.findall(r'^\s+"([^"]+)":\s*\(', load_cell[load_cell.index("SCHEDULERS = {"):], flags=re.M)

    models = sorted(p.name for p in (HERE / F["models"]).iterdir() if p.is_dir())
    poses = sorted(p.stem for p in (HERE / F["poses"]).glob("*.png"))

    model = args.model if args.model is not None else D["model"]
    cfg = args.cfg if args.cfg is not None else D["cfg"]
    steps = args.steps if args.steps is not None else D["steps"]
    sched = args.scheduler if args.scheduler is not None else D["scheduler"]
    off = OFF_SEEDS
    if cfg <= 0 or steps <= 0:
        sys.exit("--cfg and --steps must be > 0")

    print(f"\n{F['notebook']}: {len(poses)} poses x seeds {SEEDS} = {len(poses) * len(SEEDS)} images with the ControlNet on"
          f" + {off} ControlNet-off\n{model}: CFG {float(cfg)}, {int(steps)} steps, {sched}")

    out_dir = Path(F["out"])
    for name, value in [("MODEL_NAME", repr(model)), ("CFG_SCALE", repr(float(cfg))), ("STEPS", str(int(steps))),
                        ("SCHEDULER", repr(sched)), ("SEED", "0"), ("POSE_NAME", repr(poses[0])),
                        ("OUT_DIR", f'Path({out_dir.as_posix()!r})')]:
        cell1 = set_setting(cell1, name, value)

    ns = {"__name__": "__main__", "display": lambda *a, **k: None}
    os.chdir(HERE)
    print(f"\nLoading {model} ...")
    exec(cell1, ns)
    ns["OUT_DIR"].mkdir(parents=True, exist_ok=True)
    exec(load_cell, ns)

    def out_path(pose_tag, seed):
        return ns["OUT_DIR"] / f'{ns["MODEL_NAME"]}_{ns["STEPS"]}steps_cfg{ns["CFG_SCALE"]}_{ns["SCHEDULER"]}_{pose_tag}_seed{seed}.png'

    jobs = [(p, s, 1.0) for p in poses for s in SEEDS] + [("nocontrol", s, 0.0) for s in range(off)]
    todo = [j for j in jobs if not out_path(j[0], j[1]).exists()]
    print(f"{len(jobs)} images ({len(jobs) - len(todo)} already done) -> {ns['OUT_DIR']}\n")
    t0 = time.time()
    for n, (pose, seed, scale) in enumerate(todo, 1):
        ns["POSE_NAME"] = pose
        ns["POSE_IMAGE"] = ns["POSE_DIR"] / Path(F["poses"]).name / f"{poses[0] if pose == 'nocontrol' else pose}.png"
        ns["SEED"], ns["CONTROLNET_SCALE"] = seed, scale
        t = time.time()
        for cell in gen_cells:
            exec(cell, ns)
        el = time.time() - t0
        print(f"[{n}/{len(todo)}] {pose} seed {seed}: {time.time() - t:.1f} s   "
              f"(~{el / n * (len(todo) - n) / 60:.0f} min left)", flush=True)
    print(f"\nDone: {len(jobs)} images in {ns['OUT_DIR']}")


if __name__ == "__main__":
    faulthandler.enable()
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run again to continue: finished images are skipped.")
