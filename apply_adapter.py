"""Applying the trained adapter: everything needed to run it, 
used by the generation notebook (SDXL_SD15ControlNet_adapter.ipynb) 
and by training (train_map/train_adapter_3.4.py).

For adapter:
    from apply_adapter import Adapter, LatentMap, sdxl_grid_sizes
    adapter, meta = Adapter.load("models/adapter_3.4/main/adapter_last.safetensors", device)
    res_xl = adapter(res15_list, sdxl_grid_sizes(res15_list))
    adapter = Adapter()

For latent map L:
    latent_map = LatentMap("models/adapter_3.4/latent_map.safetensors", device)
    x15 = latent_map(x_sdxl, t)                       # (B, 4, h, w) -> (B, 4, h/2, w/2)
"""
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

SITES = [f"idx{i:02d}" for i in range(9)] + ["mid"]
SDXL_CHANNELS = {"idx00": 320, "idx01": 320, "idx02": 320, "idx03": 320, "idx04": 640, "idx05": 640,
                 "idx06": 640, "idx07": 1280, "idx08": 1280, "mid": 1280}


def sdxl_grid_sizes(res15):
    """SDXL (h, w) for each site from the 10 SD1.5 residuals. 
    Note: idx sites are exactly 2x SD1.5's. SDXL's mid sits on the 1/32 grid = 2x SD1.5's idx08."""
    sizes = [(2 * r.shape[-2], 2 * r.shape[-1]) for r in res15[:9]]
    return sizes + [sizes[8]]


class SiteBlock(nn.Module):
    def __init__(self, c, reduction=4):
        super().__init__()
        b = max(c // reduction, 8)
        self.down = nn.Conv2d(c, b, 1)
        self.mix = nn.Conv2d(b, b, 3, padding=1)
        self.up = nn.Conv2d(b, c, 1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return self.up(F.silu(self.mix(F.silu(self.down(x)))))


class Adapter(nn.Module):
    def __init__(self, channels=None, reduction=4):
        super().__init__()
        self.channels = dict(channels or SDXL_CHANNELS)
        self.reduction = reduction
        self.blocks = nn.ModuleDict({s: SiteBlock(c, reduction) for s, c in self.channels.items()})

    def forward(self, res15, sizes=None):
        sizes = sizes or sdxl_grid_sizes(res15)
        out = []
        for s, r, size in zip(SITES, res15, sizes):
            x = F.interpolate(r.float(), size=size, mode="bilinear", align_corners=False)
            out.append(self.blocks[s](x.to(self.blocks[s].down.weight.dtype)))   # autocast fp16 convs
        return out

    @classmethod
    def load(cls, path, device="cpu"):
        """Load A checkpoint saved by train_map/train_adapter_3.4.py -> (adapter, metadata dict)."""
        from safetensors import safe_open
        with safe_open(str(path), "pt") as f:
            meta = f.metadata()
        state = {k: v for k, v in load_file(str(path)).items()
                 if not k.startswith("base_")}
        a = cls(json.loads(meta["channels"]), int(meta["reduction"]))
        a.load_state_dict(state)
        return a.to(device), meta


class LatentMap:
    """See how L works in Method section in README.md. Hard to explain all of it here"""

    def __init__(self, path="models/adapter_3.4/latent_map.safetensors", device="cpu"):
        path = Path(path)
        self.info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        self.edges = [r[0] for r in self.info["t_ranges"]] + [self.info["t_ranges"][-1][1]]
        t = load_file(str(path))
        n = len(self.edges) - 1
        self.W = [t[f"t{k}/W"].to(device, torch.float32) for k in range(n)]
        self.b = [t[f"t{k}/b"].to(device, torch.float32) for k in range(n)]

    def t_range(self, t):
        t = float(t)
        for k in range(len(self.edges) - 2):
            if t < self.edges[k + 1]:
                return k
        return len(self.edges) - 2

    def __call__(self, x, t):
        k = self.t_range(t)
        x = F.avg_pool2d(x.float(), 2)
        return torch.einsum("oc,bchw->bohw", self.W[k], x) + self.b[k][None, :, None, None]
