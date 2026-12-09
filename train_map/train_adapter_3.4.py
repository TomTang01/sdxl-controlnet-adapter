"""train the adapter on the data from preparation/prepare_adapter_data_3.4.py. Detail see the Method section in the README.md

Just use the following:
    .venv\\Scripts\\python train_map\\train_adapter_3.4.py --pilot          (300 steps: test memory, speed, loss, samples)
    .venv\\Scripts\\python train_map\\train_adapter_3.4.py --steps 20000    (defualt is 5,000 steps)
    .venv\\Scripts\\python train_map\\train_adapter_3.4.py --resume         (continue the run from its last checkpoint)
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))                       # apply_adapter.py
sys.path.insert(0, str(HERE / "train_map"))         # encode.py, load_models.py, noise.py
from apply_adapter import SITES, Adapter, LatentMap
from encode import sdxl_time_ids
from load_models import load_unet, load_vae
from noise import ALPHAS_CUMPROD, add_noise

DATA = Path("data/adapter_3.4")
CN15_DIR = Path("models/openpose/control_v11p_sd15_openpose")
LATENT_MAP = Path("models/adapter_3.4/latent_map.safetensors")
SAMPLE_POSES = ["standing_08", "sitting_01"]        # calibration candidates
SAMPLE_POSE_DIR = Path("poses/eval_3.2/candidates/sdxl_832x1216")
VAL_EVERY = 500
LR, WARMUP, ACCUM, EMPTY_PROB = 1e-4, 200, 4, 0.15
SAMPLE_EVERY, N_VAL, UNET_FP8, SEED = 500, 48, False, 0


def log(msg, f=None):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if f:
        f.write(line + "\n")
        f.flush()


# Training part
def n_params(adapter):
    return sum(p.numel() for p in adapter.parameters())


def save_adapter(adapter, path, extra=None):
    """Checkpoint: float32 weights + metadata (channels, reduction, extra).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"channels": json.dumps(adapter.channels), "reduction": str(adapter.reduction),
            **{k: str(v) for k, v in (extra or {}).items()}}
    tmp = path.with_suffix(".tmp")
    save_file({k: v.detach().float().contiguous() for k, v in adapter.state_dict().items()}, str(tmp), metadata=meta)
    tmp.replace(path)


# Frozen part
class Frozen:
    """SDXL UNet, SD1.5 ControlNet and the latent map L."""

    def __init__(self, device, unet_fp8, size):
        from diffusers import ControlNetModel
        self.device, self.dtype = device, torch.float16 if device == "cuda" else torch.float32
        unet = load_unet("sdxl").to(self.dtype)
        if unet_fp8 and device == "cuda":
            unet.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=self.dtype)
        self.unet = unet.to(device)
        self.unet.enable_gradient_checkpointing()
        variant = "fp16" if (CN15_DIR / "diffusion_pytorch_model.fp16.safetensors").exists() else None
        self.cn = ControlNetModel.from_pretrained(CN15_DIR, torch_dtype=self.dtype, variant=variant).to(device)
        for m in (self.unet, self.cn):
            m.eval().requires_grad_(False)
        self.latent_map = LatentMap(LATENT_MAP, device)
        W, H = size
        self.time_ids = sdxl_time_ids(W, H).to(device, self.dtype)

    def latent_to_sd15(self, x, t):
        return self.latent_map(x, t).to(self.dtype)

    @torch.no_grad()
    def residuals15(self, xt, t, sd15_emb, cond):
        """SD1.5 ControlNet on L(x_t) -> the 10 residuals to SDXL (idx00-08 + mid)."""
        tt = torch.full((xt.shape[0],), int(t), device=self.device)
        down, mid = self.cn(self.latent_to_sd15(xt, t), tt, encoder_hidden_states=sd15_emb.to(self.dtype),
                            controlnet_cond=cond.to(self.dtype), conditioning_scale=1.0, return_dict=False)
        return list(down[:9]) + [mid]

    def eps(self, xt, t, tokens, pooled, residuals=None):
        n = xt.shape[0]
        kw = {}
        if residuals is not None:
            kw = dict(down_block_additional_residuals=[r.to(self.dtype) for r in residuals[:9]],
                      mid_block_additional_residual=residuals[9].to(self.dtype))
        tt = torch.full((n,), int(t), device=self.device)
        return self.unet(xt.to(self.dtype), tt, encoder_hidden_states=tokens.to(self.dtype),
                         added_cond_kwargs={"text_embeds": pooled.to(self.dtype),
                                            "time_ids": self.time_ids.repeat(n, 1)}, **kw).sample





class Data:
    def __init__(self, empty_prob, seed):
        self.m = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
        have = lambda p: (DATA / "samples" / f"{p['photo_id']:012d}.safetensors").exists()
        self.train = [p["photo_id"] for p in self.m["photos"] if p["split"] == "train" and have(p)]
        self.val = [p["photo_id"] for p in self.m["photos"] if p["split"] == "val" and have(p)]
        if not self.train or not self.val:
            sys.exit("run preparation\\prepare_adapter_data_3.4.py first")
        c = load_file(str(DATA / "common.safetensors"))
        self.sd15_empty = c["sd15_empty"][None]
        self.sample = (c["sample_sdxl_tokens"][None], c["sample_sdxl_pooled"][None], c["sample_sd15_tokens"][None])
        self.empty_prob = empty_prob
        self.rng = random.Random(seed)

    def get(self, pid, caption=None):
        """-> latent (1,4,h,w), cond (1,3,H,W) in [0,1], sdxl tokens, pooled, sd15 tokens."""
        with safe_open(str(DATA / "samples" / f"{pid:012d}.safetensors"), "pt") as f:
            lat = f.get_tensor("latent")[None]
            cond = f.get_tensor("skeleton")[None].float() / 255
            k = f.get_slice("sdxl_tokens").get_shape()[0]
            if caption is None:
                caption = -1 if self.rng.random() < self.empty_prob else self.rng.randrange(k)
            if caption == -1:
                tok = torch.zeros(1, *f.get_slice("sdxl_tokens").get_shape()[1:], dtype=torch.float16)
                pooled = torch.zeros(1, *f.get_slice("sdxl_pooled").get_shape()[1:], dtype=torch.float16)
                sd15 = self.sd15_empty
            else:
                tok = f.get_slice("sdxl_tokens")[caption:caption + 1]
                pooled = f.get_slice("sdxl_pooled")[caption:caption + 1]
                sd15 = f.get_slice("sd15_tokens")[caption:caption + 1]
        return lat, cond, tok, pooled, sd15

    def epoch_order(self):
        order = list(self.train)
        self.rng.shuffle(order)
        return order


def val_set(data, n):
    pids = [data.val[i % len(data.val)] for i in range(n)]
    ts = [int((i + 0.5) * 1000 / n) for i in range(n)]
    return list(zip(pids, ts, range(n)))


@torch.no_grad()
def val_loss(fz, data, vset, mode, adapter=None):
    losses = []
    for pid, t, seed in vset:
        lat, cond, tok, pooled, sd15 = data.get(pid, caption=0)
        x0 = lat.to(fz.device).float()
        eps = torch.randn(x0.shape, generator=torch.Generator().manual_seed(1000 + seed)).to(fz.device)
        xt = add_noise(x0, eps, [t])
        res = None
        if mode != "off":
            res15 = fz.residuals15(xt, t, sd15.to(fz.device), cond.to(fz.device))
            with torch.autocast(fz.device, dtype=torch.float16, enabled=fz.device == "cuda"):
                res = adapter(res15)
        pred = fz.eps(xt, t, tok.to(fz.device), pooled.to(fz.device), res)
        losses.append(F.mse_loss(pred.float(), eps).item())
    return float(np.mean(losses))


def load_pose(path, size):
    W, H = size
    img = Image.open(path).convert("RGB")
    s = min(W / img.width, H / img.height)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.BICUBIC)
    canvas = Image.new("RGB", size)
    canvas.paste(img, ((W - img.width) // 2, (H - img.height) // 2))
    return canvas, torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255).permute(2, 0, 1)[None]


@torch.no_grad()
def sample_images(fz, data, adapter, vae, size, steps=20, cfg=5.0, seed=0):
    """One image per sample pose. adapter None = ControlNet off."""
    from diffusers import DPMSolverMultistepScheduler
    W, H = size
    tok_p, pooled_p, sd15_p = (x.to(fz.device) for x in data.sample)
    tok = torch.cat([torch.zeros_like(tok_p), tok_p])
    pooled = torch.cat([torch.zeros_like(pooled_p), pooled_p])
    sd15 = torch.cat([data.sd15_empty.to(fz.device), sd15_p])
    out = []
    for name in SAMPLE_POSES:
        skel_img, cond = load_pose(SAMPLE_POSE_DIR / f"{name}.png", (W // 2, H // 2))
        cond = cond.to(fz.device).repeat(2, 1, 1, 1)
        sched = DPMSolverMultistepScheduler(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
                                            beta_schedule="scaled_linear", algorithm_type="sde-dpmsolver++",
                                            solver_order=2, steps_offset=1)
        sched.set_timesteps(steps, device=fz.device)
        gen = torch.Generator("cpu").manual_seed(seed)
        lat = torch.randn((1, 4, H // 8, W // 8), generator=gen).to(fz.device) * sched.init_noise_sigma
        for t in sched.timesteps:
            x = sched.scale_model_input(torch.cat([lat] * 2), t)
            res = None
            if adapter is not None:
                res15 = fz.residuals15(x, t, sd15, cond)
                with torch.autocast(fz.device, dtype=torch.float16, enabled=fz.device == "cuda"):
                    res = adapter(res15)
            e_neg, e_pos = fz.eps(x, t, tok, pooled, res).float().chunk(2)
            lat = sched.step(e_neg + cfg * (e_pos - e_neg), t, lat, generator=gen).prev_sample
        if fz.device == "cuda":
            vae.to(fz.device)
        img = vae.decode(lat.to(vae.dtype).to(vae.device) / vae.config.scaling_factor).sample
        if fz.device == "cuda":
            vae.to("cpu")
            torch.cuda.empty_cache()
        img = ((img[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        out.append((name, skel_img, Image.fromarray(img)))
    return out


def save_strip(path, off_imgs, adapter_imgs, label):
    from PIL import ImageDraw
    w, h = adapter_imgs[0][2].size
    tw, th = w // 2, h // 2
    sheet = Image.new("RGB", (3 * tw, len(adapter_imgs) * th + 30), "white")
    d = ImageDraw.Draw(sheet)
    d.text((6, 8), f"{label}    columns: skeleton | ControlNet off | adapter", fill="black")
    for r, ((name, skel, img), (_, _, off)) in enumerate(zip(adapter_imgs, off_imgs)):
        for c, im in enumerate([skel.resize((tw, th)), off.resize((tw, th)), img.resize((tw, th))]):
            sheet.paste(im, (c * tw, 30 + r * th))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", action="store_true", help="300 steps, run name 'pilot'")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    args.lr, args.warmup, args.accum, args.empty_prob = LR, WARMUP, ACCUM, EMPTY_PROB
    args.sample_every, args.n_val, args.unet_fp8, args.seed = SAMPLE_EVERY, N_VAL, UNET_FP8, SEED
    args.val_every = 100 if args.pilot else VAL_EVERY
    if args.pilot:
        args.steps, args.sample_every = 300, 300
    run = "pilot" if args.pilot else "main"
    os.chdir(HERE)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path("models/adapter_3.4") / run
    out_dir.mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(exist_ok=True)
    logf = open(Path("logs") / f"train_adapter_3.4_{run}.log", "a", encoding="utf-8")
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    log(f"=== run '{run}': {args.steps} steps, lr {args.lr}, accum {args.accum}, "
        f"unet fp8 {args.unet_fp8}, device {gpu}", logf)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    data = Data(args.empty_prob, args.seed)
    size = tuple(data.m["size"])
    log(f"data: {len(data.train)} train / {len(data.val)} val photos at {size[0]}x{size[1]}", logf)
    t0 = time.time()
    fz = Frozen(device, args.unet_fp8, size)
    lat, cond, tok, pooled, sd15 = data.get(data.train[0], caption=0)
    channels = {site: r.shape[1] for site, r in zip(SITES, fz.residuals15(
        lat.to(device).float(), 500, sd15.to(device), cond.to(device)))}
    adapter = Adapter(channels).to(device)
    log(f"models loaded in {time.time() - t0:.0f} s; adapter {n_params(adapter) / 1e6:.1f} M trainable parameters"
        + (f"; VRAM {torch.cuda.memory_allocated() / 2**30:.1f} GB" if device == "cuda" else ""), logf)
    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    vae = load_vae("sdxl")
    if device == "cuda":
        vae.enable_tiling()

    step, order, pos, elapsed_before = 0, data.epoch_order(), 0, 0.0
    noise_gen = torch.Generator().manual_seed(args.seed)
    state_path = out_dir / "state.pt"
    if args.resume and state_path.exists():
        st = torch.load(state_path, weights_only=False)
        adapter.load_state_dict(st["adapter"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        step, order, pos, elapsed_before = st["step"], st["order"], st["pos"], st["elapsed"]
        data.rng.setstate(st["data_rng"])
        noise_gen.set_state(st["noise_rng"])
        random.setstate(st["py_rng"])
        log(f"resumed at step {step}", logf)

    vset = val_set(data, args.n_val)
    base_file = out_dir / "val_baselines.json"
    if base_file.exists():
        base = json.loads(base_file.read_text())
    else:
        t1 = time.time()
        base = {"off": val_loss(fz, data, vset, "off")}
        base_file.write_text(json.dumps(base))
        log(f"validation baseline ({time.time() - t1:.0f} s): off {base['off']:.5f}", logf)
    samples_dir = Path("outputs/adapter_3.4_samples") / run
    off_imgs = None
    if args.sample_every:
        t1 = time.time()
        off_imgs = sample_images(fz, data, None, vae, size)
        for name, _, img in off_imgs:
            samples_dir.mkdir(parents=True, exist_ok=True)
            img.save(samples_dir / f"off_{name}.png")
        log(f"ControlNet-off sample images in {time.time() - t1:.0f} s", logf)

    loss_csv = open(Path("logs") / f"train_adapter_3.4_{run}_loss.csv", "a", newline="")
    val_csv = open(Path("logs") / f"train_adapter_3.4_{run}_val.csv", "a", newline="")
    lw, vw = csv.writer(loss_csv), csv.writer(val_csv)
    if step == 0:
        lw.writerow(["step", "loss", "lr", "s_per_step", "peak_vram_gb"])
        vw.writerow(["step", "val_adapter", "val_off"])
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def lr_at(s):
        return args.lr * min(1.0, (s + 1) / max(1, args.warmup))

    def checkpoint(tag):
        save_adapter(adapter, out_dir / f"adapter_{tag}.safetensors", {"step": step, "run": run})
        save_adapter(adapter, out_dir / "adapter_last.safetensors", {"step": step, "run": run})
        tmp = state_path.with_suffix(".tmp")
        torch.save(dict(adapter=adapter.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), step=step,
                        order=order, pos=pos, elapsed=elapsed_before + time.time() - t_run,
                        data_rng=data.rng.getstate(), noise_rng=noise_gen.get_state(), py_rng=random.getstate(),
                        args=vars(args)), tmp)
        tmp.replace(state_path)

    adapter.train()
    t_run, t_win, losses = time.time(), time.time(), []
    opt.zero_grad(set_to_none=True)
    while step < args.steps:
        if pos >= len(order):
            order, pos = data.epoch_order(), 0
        pid = order[pos]
        pos += 1
        lat, cond, tok, pooled, sd15 = data.get(pid)
        x0 = lat.to(device).float()
        t = random.randrange(1000)
        eps = torch.randn(x0.shape, generator=noise_gen).to(device)
        xt = add_noise(x0, eps, [t])
        res15 = fz.residuals15(xt, t, sd15.to(device), cond.to(device))
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            res = adapter(res15)
            pred = fz.eps(xt, t, tok.to(device), pooled.to(device), res)
        loss = F.mse_loss(pred.float(), eps)
        if not torch.isfinite(loss):
            log(f"step {step}: loss is {loss.item()}, skipped", logf)
            opt.zero_grad(set_to_none=True)
            step += 1
            continue
        scaler.scale(loss / args.accum).backward()
        losses.append(loss.item())
        step += 1
        if step % args.accum == 0:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
        if step % 50 == 0 or step == args.steps:
            sps = (time.time() - t_win) / len(losses)
            peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
            lw.writerow([step, f"{np.mean(losses):.5f}", f"{lr_at(step):.2e}", f"{sps:.2f}", f"{peak:.2f}"])
            loss_csv.flush()
            left = sps * (args.steps - step) / 3600
            log(f"step {step}/{args.steps}  loss {np.mean(losses):.4f}  {sps:.2f} s/step  peak VRAM {peak:.1f} GB  "
                f"~{left:.1f} h left", logf)
            losses, t_win = [], time.time()
        if args.val_every and step % args.val_every == 0:
            adapter.eval()
            v = val_loss(fz, data, vset, "adapter", adapter)
            adapter.train()
            vw.writerow([step, f"{v:.5f}", f"{base['off']:.5f}"])
            val_csv.flush()
            log(f"validation at step {step}: adapter {v:.5f}  (off {base['off']:.5f}; "
                f"{'better' if v < base['off'] else 'not better'} than off)", logf)
        if args.sample_every and step % args.sample_every == 0:
            checkpoint(f"step{step:05d}")
            adapter.eval()
            imgs = sample_images(fz, data, adapter, vae, size)
            adapter.train()
            save_strip(samples_dir / f"step{step:05d}.png", off_imgs, imgs, f"run {run}, step {step}")
            log(f"checkpoint + samples at step {step}: {samples_dir / f'step{step:05d}.png'}", logf)
            t_win = time.time()
    if step % max(1, args.sample_every or 1) != 0 or not args.sample_every:
        checkpoint(f"step{step:05d}")
    total = elapsed_before + time.time() - t_run
    log(f"done: {step} steps, training time {total / 3600:.2f} h on {gpu} "
        f"(= {total / 3600:.2f} GPU-hours on this GPU)", logf)
    if args.pilot:
        rows = list(csv.reader(open(Path("logs") / f"train_adapter_3.4_{run}_loss.csv")))[1:]
        sps = float(rows[-1][3]) if rows else float("nan")
        log(f"PILOT: {sps:.2f} s/step -> a 5,000-step run would take ~{sps * 5000 / 3600:.1f} h; "
            f"peak VRAM {max(float(r[4]) for r in rows):.1f} GB", logf)


if __name__ == "__main__":
    main()
