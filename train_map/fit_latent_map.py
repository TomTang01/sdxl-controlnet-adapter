"""Sec. 3.4: fit the latent map L (SDXL latent -> SD1.5 latent).
Run train_map\\download_images_for_latent_map.py first: it downloads the photos this fit needs.

    .venv\\Scripts\\python train_map\\fit_latent_map.py
"""
import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "train_map"))         # encode.py, load_models.py, noise.py
from encode import check_finite, encode_image, load_photo
from load_models import load_vae
from noise import add_noise, make_noise

SPLITS = ("train", "val", "test")
N_RANGES = 5                         # t-ranges [0, 200), [200, 400), [400, 600), [600, 800), [800, 1000)
LAMBDAS = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
MANIFEST = "data/latent_map_3.4/samples.json"
MAP_DIR, RESULTS_DIR = Path("models/adapter_3.4"), Path("outputs/results")


def t_range(t, n_ranges=N_RANGES):
    return min(int(t) * n_ranges // 1000, n_ranges - 1)


def range_edges(n_ranges=N_RANGES):
    return [1000 * k // n_ranges for k in range(n_ranges + 1)]


def assign_splits(manifest):
    """sample_id -> train / val / test (held-out photos alternate val / test by photo id)."""
    held = sorted(p["photo_id"] for p in manifest["photos"] if p["split"] == "heldout")
    photo_split = {pid: ("val" if i % 2 == 0 else "test") for i, pid in enumerate(held)}
    return {s["sample_id"]: ("train" if s["split"] == "train" else photo_split[s["photo_id"]])
            for s in manifest["samples"]}


# ridge from sums
"""Idea:
Step 1: add up the totals. Each sample's pixels are added to these and then thrown away:
    Get n, get Σx, Σy, Σx², Σyx, and Σy²

Step 2: turn the totals into means and covariances
    Get mean_x (mx), mean_y (my), Cov_xx (cxx), and Cov_yx (cyx)

Step 3: fit ridge
    W = C_yx / (C_xx + λ·(mean-eigenvalue))
    b = mean y - W · mean x
"""

@dataclass
class Sums:
    n: torch.Tensor
    sx: torch.Tensor
    sy: torch.Tensor
    xx: torch.Tensor
    yx: torch.Tensor
    yy: torch.Tensor

    def __add__(self, o):
        return Sums(*(getattr(self, f) + getattr(o, f) for f in ("n", "sx", "sy", "xx", "yx", "yy")))

    @property
    def mx(self):
        return self.sx / self.n

    @property
    def my(self):
        return self.sy / self.n

    @property
    def cxx(self):
        return self.xx / self.n - torch.outer(self.mx, self.mx)

    @property
    def cyx(self):
        return self.yx / self.n - torch.outer(self.my, self.mx)


def ridge(s, lam):
    """W = C_yx (C_xx + lam * mean-eigenvalue * I)^-1, b = mean_y - W mean_x."""
    cxx = s.cxx
    a = cxx + lam * torch.trace(cxx) / cxx.shape[0] * torch.eye(cxx.shape[0], dtype=cxx.dtype)
    W = torch.linalg.solve(a, s.cyx.T).T
    return W, s.my - W @ s.mx


def sse(s, W, b):
    """sum over the group's pixels of ||y - (W x + b)||^2"""
    return (torch.trace(s.yy) - 2 * (W * s.yx).sum() - 2 * b @ s.sy
            + ((W.T @ W) * s.xx).sum() + 2 * b @ (W @ s.sx) + s.n * (b @ b))


def sst(s):
    return torch.trace(s.yy) - (s.sy @ s.sy) / s.n


def r2(s, W, b):
    return float("nan") if float(s.n) == 0 else float(1 - sse(s, W, b) / sst(s))




@torch.no_grad()
def latents(manifest, device, log):
    """photo_id -> {"sd15": x_0, "sdxl": x_0}"""
    photos = {p["photo_id"]: p for p in manifest["photos"]}
    out = {pid: {} for pid in photos}
    for fam in ("sd15", "sdxl"):
        t0 = time.time()
        size = tuple(manifest["sizes"][fam])
        vae = load_vae(fam).to(device)
        for pid, p in photos.items():
            out[pid][fam] = check_finite(f"latent of {p['file']}", encode_image(vae, load_photo(p["file"], p["crop"], size))).float().cpu()
        del vae
        if device == "cuda":
            torch.cuda.empty_cache()
        log(f"[{fam}] encoded {len(photos)} photos at {size[0]}x{size[1]} in {time.time() - t0:.0f} s")
    return out


def sums(manifest, x0, log):
    """Sums per split x t-range of the pixel pairs, in shifted coordinates.
    x = pooled SDXL x_t, y = SD1.5 x_t

    Requirement: SDXL must be exactly 2x SD1.5 and a multiple of 16
    """
    sdxl_w, sdxl_h = manifest["sizes"]["sdxl"]
    sd15_w, sd15_h = manifest["sizes"]["sd15"]
    hw = (sdxl_h // 8, sdxl_w // 8)
    split_of = assign_splits(manifest)
    S, R = len(SPLITS), N_RANGES
    z = lambda *shape: torch.zeros(*shape, dtype=torch.float64)
    st = None
    counts = torch.zeros(S, R, dtype=torch.long)
    for s in manifest["samples"]:
        t = torch.tensor([s["t"]])
        xt = {fam: add_noise(x0[s["photo_id"]][fam], make_noise(s["noise_seed"], hw, fam), t).half().float() for fam in ("sd15", "sdxl")}
        x = F.avg_pool2d(xt["sdxl"], 2)[0].reshape(4, -1)
        y = xt["sd15"][0].reshape(4, -1)
        if st is None:
            st = dict(shift_x=x.mean(1), shift_y=y.mean(1), n=z(S, R), sx=z(S, R, 4), sy=z(S, R, 4), xx=z(S, R, 4, 4), yx=z(S, R, 4, 4), yy=z(S, R, 4, 4))
        x, y = x - st["shift_x"][:, None], y - st["shift_y"][:, None]
        si, ri = SPLITS.index(split_of[s["sample_id"]]), t_range(s["t"])
        counts[si, ri] += 1
        st["n"][si, ri] += x.shape[1]
        st["sx"][si, ri] += x.sum(1).double()
        st["sy"][si, ri] += y.sum(1).double()
        st["xx"][si, ri] += (x @ x.T).double()
        st["yx"][si, ri] += (y @ x.T).double()
        st["yy"][si, ri] += (y @ y.T).double()
    log(f"[sums] {len(manifest['samples'])} samples; per split x t-range:\n" + "\n".join(f"{name:5s} " + " ".join(f"{int(c):4d}" for c in counts[i]) for i, name in enumerate(SPLITS)))
    return st, counts


def group(st, split, ranges):
    out = None
    for r in ranges:
        g = Sums(*(st[k][split, r] for k in ("n", "sx", "sy", "xx", "yx", "yy")))
        out = g if out is None else out + g
    return out



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    os.chdir(HERE)
    log = lambda s: print(s, flush=True)
    manifest = json.loads(Path(MANIFEST).read_text(encoding="utf-8"))
    missing = [p["file"] for p in manifest["photos"] if not Path(p["file"]).exists()]
    if missing:
        sys.exit("Photos are missing. run train_map\\download_images_for_latent_map.py first")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False

    st, counts = sums(manifest, latents(manifest, device, log), log)
    if counts[1].sum() == 0 or counts[2].sum() == 0:
        sys.exit("no val or test samples: the manifest needs held-out photos")
    edges, ALL = range_edges(), list(range(N_RANGES))
    tr, va, te = (group(st, i, ALL) for i in range(3))
    tr_r, va_r, te_r = ([group(st, i, [r]) for r in ALL] for i in range(3))

    maps, per = {}, []
    for r in ALL:
        best = None
        for lam in LAMBDAS:
            Wb = ridge(tr_r[r], lam)
            sc = r2(va_r[r], *Wb)
            if best is None or (not math.isnan(sc) and (math.isnan(best[2]) or sc > best[2])):
                best = (lam, Wb, sc)
        lam, (W, b), _ = best
        per.append(dict(t_range=[edges[r], edges[r + 1]], lam=lam, W=W, b=b, r2_val=r2(va_r[r], W, b),
                        r2_test=r2(te_r[r], W, b)))
        maps[f"t{r}/W"] = W.float().contiguous()
        maps[f"t{r}/b"] = (b + st["shift_y"].double() - W @ st["shift_x"].double()).float().contiguous()
    overall = {}
    for name, whole, parts in (("train", tr, tr_r), ("val", va, va_r), ("test", te, te_r)):
        tot = sum(float(sse(parts[r], per[r]["W"], per[r]["b"])) for r in ALL if float(parts[r].n) > 0)
        overall[name] = 1 - tot / float(sst(whole))
    log("[fit] test R^2: overall {:.3f}; by t-range ".format(overall["test"])
        + ", ".join(f"{p['t_range'][0]}-{p['t_range'][1]} {p['r2_test']:.3f} (λ {p['lam']:g})" for p in per))

    out = MAP_DIR
    out.mkdir(parents=True, exist_ok=True)
    save_file(maps, str(out / "latent_map.safetensors"))
    meta = dict(
        made=time.strftime("%Y-%m-%d %H:%M"), script="train_map/fit_latent_map.py", manifest=MANIFEST,
        samples=len(manifest["samples"]), photos=len(manifest["photos"]), sizes=manifest["sizes"],
        counts_split_x_range=counts.tolist(), splits=list(SPLITS), t_ranges=[p["t_range"] for p in per],
        lambdas_tried=LAMBDAS,
        lambda_chosen=[p["lam"] for p in per], r2=overall,
        r2_by_t_range={"val": [p["r2_val"] for p in per], "test": [p["r2_test"] for p in per]})
    (out / "latent_map.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log(f"[fit] wrote {out / 'latent_map.safetensors'} and {out / 'latent_map.json'}")

    res = RESULTS_DIR
    res.mkdir(parents=True, exist_ok=True)
    L = ["# Sec. 3.4: latent map L (SDXL latent → SD1.5 latent)", "",
         f"Written by `sd-txt2img/train_map/fit_latent_map.py` on {meta['made']} (rerun the script rather than editing). "
         "Map: `sd-txt2img/models/adapter_3.4/latent_map.safetensors` (+ `.json`).", "",
         f"{meta['photos']} COCO person photos × 4 noise levels = {meta['samples']} samples; both VAEs encode the same "
         "photo (SD1.5 512×768, SDXL 1024×1536) and both latents get the same noise at the same t. "
         "L = W · avgpool₂ₓ₂(SDXL latent) + b per pixel, one ridge fit per t-range; λ chosen on the val photos, R² on "
         "the test photos (held-out photos, alternating). Samples per split: "
         + ", ".join(f"{n} {int(c)}" for n, c in zip(SPLITS, counts.sum(1))) + ".", "",
         f"**Test R² overall: {overall['test']:.3f}** (train {overall['train']:.3f}, val {overall['val']:.3f}).", "",
         "| t-range | λ | val R² | test R² |", "|---|---|---|---|"]
    L += [f"| {p['t_range'][0]}–{p['t_range'][1] - 1} | {p['lam']:g} | {p['r2_val']:.3f} | {p['r2_test']:.3f} |"
          for p in per]
    L += ["", "Per-range R² uses each range's own target mean, so it is not comparable with the overall R².",
          "R² = 1 − squared error / variance of the SD1.5 latent; 1 = perfect, 0 = no better than its mean."]
    (res / "3.4_latent_map.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"[fit] wrote {res / '3.4_latent_map.md'}")


if __name__ == "__main__":
    main()
