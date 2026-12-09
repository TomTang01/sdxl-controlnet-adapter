"""Generate all Sec. 3.4 evaluation images for one model in one go:
32 poses (poses/sdxl_832x1216) x seeds 0 and 1 = 64 images with the SD1.5 OpenPose ControlNet driving SDXL through the trained adapter.
No ControlNet-off images: the Sec. 3.2 ones in outputs/sdxl/ are reused.

Run from the sd-txt2img folder. With no options it makes the SDXL base images with Sec. 3.2 settings, strength 1:

    .venv\\Scripts\\python evaluation\\run_eval_3.4.py --model juggernautXL_ragnarok --cfg 3 --steps 30 --scheduler "DPM++ 2M SDE"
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
    "sdxl": dict(notebook="SDXL_SD15ControlNet_adapter.ipynb", models="models/sdxl", poses="poses/sdxl_832x1216", out="outputs/sdxl_3.4"),
}
SEEDS = [0, 1]
DEFAULTS = {
    "sdxl": dict(model="sdXL_v10VAEFix", cfg=5.0, steps=30, scheduler="DPM++ 2M SDE"),
}
FAMILY, STRENGTH = "sdxl", 1.0                      # STRENGTH: adapter strength (CONTROLNET_SCALE), chosen in calibration
ADAPTER = "models/adapter_3.4/main/adapter_last.safetensors"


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
    ap.add_argument("--model", help="folder name in models/sdxl (default: the family's base model)")
    ap.add_argument("--cfg", type=float, help="default: the family's base-model setting")
    ap.add_argument("--steps", type=int, help="default: the family's base-model setting")
    ap.add_argument("--scheduler", help="default: the family's base-model setting")
    args = ap.parse_args()

    family = FAMILY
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
    strength = STRENGTH
    if cfg <= 0 or steps <= 0:
        sys.exit("--cfg and --steps must be > 0")

    print(f"\n{F['notebook']}: {len(poses)} poses x seeds {SEEDS} = {len(poses) * len(SEEDS)} images with the adapter"
          f" at strength {strength:g}\n{model}: CFG {float(cfg)}, {int(steps)} steps, {sched}")

    out_dir = Path(F["out"]) / f"adapter_s{strength:g}"
    for name, value in [("MODEL_NAME", repr(model)), ("CFG_SCALE", repr(float(cfg))), ("STEPS", str(int(steps))),
                        ("SCHEDULER", repr(sched)), ("SEED", "0"), ("POSE_NAME", repr(poses[0])),
                        ("OUT_DIR", f'Path({out_dir.as_posix()!r})'), ("ADAPTER_PATH", f'Path({Path(ADAPTER).as_posix()!r})')]:
        cell1 = set_setting(cell1, name, value)

    ns = {"__name__": "__main__", "display": lambda *a, **k: None}
    os.chdir(HERE)
    print(f"\nLoading {model} ...")
    exec(cell1, ns)
    ns["OUT_DIR"].mkdir(parents=True, exist_ok=True)
    exec(load_cell, ns)

    def out_path(pose_tag, seed):
        return ns["OUT_DIR"] / f'{ns["MODEL_NAME"]}_{ns["STEPS"]}steps_cfg{ns["CFG_SCALE"]}_{ns["SCHEDULER"]}_{pose_tag}_seed{seed}.png'

    jobs = [(p, s, strength) for p in poses for s in SEEDS]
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
