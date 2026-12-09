"""Helper for load the SD1.5 or SDXL parts for prepare_adapter_data_3.4.py, fit_latent_map.py, and train_adapter_3.4.py.
Same loading code as cell 2 of SD1.5.ipynb and SDXL.ipynb, without schedulers, freeingmodels between re-runs.
"""
import json
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
from diffusers import AutoencoderKL, UNet2DConditionModel

MODELS = Path("models")
SD_DIR = MODELS / "sd1.5" / "stable-diffusion-v1-5"
SDXL_CKPT = MODELS / "sdxl" / "sdXL_v10VAEFix"
DTYPE = torch.float16


def _ready(model, dtype):
    return model.to(dtype).eval().requires_grad_(False)


def _single_file(path):
    path = Path(path)
    if path.is_dir():
        found = sorted(path.glob("*.safetensors"))
        if len(found) != 1:
            raise FileNotFoundError(f"expected exactly one .safetensors in {path}, found {[p.name for p in found]}")
        path = found[0]
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing")
    return path


# SD1.5
def _fp16_variant(folder, weights_file):
    return "fp16" if (folder / weights_file.replace(".safetensors", ".fp16.safetensors")).exists() else None


def _sd15_part(cls, sub, weights_file):
    folder = SD_DIR / sub
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} is missing: run preparation\\download_models.py")
    return cls.from_pretrained(folder, torch_dtype=DTYPE, variant=_fp16_variant(folder, weights_file))


# SDXL
UNET_PREFIX = "model.diffusion_model."
VAE_PREFIX = "first_stage_model."
CLIP_L_PREFIX = "conditioner.embedders.0.transformer."   # OpenAI CLIP ViT-L/14
CLIP_G_PREFIX = "conditioner.embedders.1.model."         # OpenCLIP ViT-bigG/14

SDXL_UNET_CONFIG = {
    "sample_size": 128, "in_channels": 4, "out_channels": 4,
    "down_block_types": ["DownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D"],
    "up_block_types": ["CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D"],
    "block_out_channels": [320, 640, 1280],
    "layers_per_block": 2,
    "transformer_layers_per_block": [1, 2, 10],
    "attention_head_dim": [5, 10, 20],
    "cross_attention_dim": 2048,
    "use_linear_projection": True,
    "addition_embed_type": "text_time",
    "addition_time_embed_dim": 256,
    "projection_class_embeddings_input_dim": 2816,
    "act_fn": "silu", "norm_num_groups": 32, "norm_eps": 1e-5,
    "flip_sin_to_cos": True, "freq_shift": 0,
}
SDXL_VAE_CONFIG = {
    "in_channels": 3, "out_channels": 3, "latent_channels": 4,
    "down_block_types": ["DownEncoderBlock2D"] * 4,
    "up_block_types": ["UpDecoderBlock2D"] * 4,
    "block_out_channels": [128, 256, 512, 512],
    "layers_per_block": 2, "act_fn": "silu", "norm_num_groups": 32,
    "sample_size": 1024,
    "scaling_factor": 0.13025,
    "force_upcast": True,
}
CLIP_L_CONFIG = dict(vocab_size=49408, hidden_size=768, intermediate_size=3072, num_hidden_layers=12,
                     num_attention_heads=12, max_position_embeddings=77, hidden_act="quick_gelu", projection_dim=768)
CLIP_G_CONFIG = dict(vocab_size=49408, hidden_size=1280, intermediate_size=5120, num_hidden_layers=32,
                     num_attention_heads=20, max_position_embeddings=77, hidden_act="gelu", projection_dim=1280)

_config_dir = None


def _sdxl_config_dir():
    global _config_dir
    if _config_dir is None:
        _config_dir = Path(tempfile.mkdtemp(prefix="sdxl-config-"))
        for sub, cfg in (("unet", SDXL_UNET_CONFIG), ("vae", SDXL_VAE_CONFIG)):
            (_config_dir / sub).mkdir()
            (_config_dir / sub / "config.json").write_text(json.dumps(cfg))
    return str(_config_dir)


def _read_weights(path, prefix, strip=False):
    with safe_open(str(path), framework="pt") as f:
        weights = {(k[len(prefix):] if strip else k): f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
    return weights


def _load_text_weights(model, weights, name):
    if not any(k.startswith("text_model.") for k in model.state_dict()):
        weights = {k.removeprefix("text_model."): v for k, v in weights.items()}
    result = model.load_state_dict(weights, strict=False)
    return model


def _openclip_to_transformers(w):
    out = {
        "text_model.embeddings.token_embedding.weight": w["token_embedding.weight"],
        "text_model.embeddings.position_embedding.weight": w["positional_embedding"],
        "text_model.final_layer_norm.weight": w["ln_final.weight"],
        "text_model.final_layer_norm.bias": w["ln_final.bias"],
        "text_projection.weight": w["text_projection"].T.contiguous(),
    }
    rename = {"ln_1.": "layer_norm1.", "ln_2.": "layer_norm2.", "mlp.c_fc.": "mlp.fc1.",
              "mlp.c_proj.": "mlp.fc2.", "attn.out_proj.": "self_attn.out_proj."}
    for k, v in w.items():
        if not k.startswith("transformer.resblocks."):
            continue
        i, rest = k[len("transformer.resblocks."):].split(".", 1)
        base = f"text_model.encoder.layers.{i}."
        if rest.startswith("attn.in_proj_"):
            kind = rest.rsplit("_", 1)[1]
            for proj, part in zip(("q_proj", "k_proj", "v_proj"), v.chunk(3)):
                out[f"{base}self_attn.{proj}.{kind}"] = part.contiguous()
            continue
        for old, new in rename.items():
            if rest.startswith(old):
                rest = new + rest[len(old):]
                break
        out[base + rest] = v
    return out






def load_tokenizer():
    return CLIPTokenizer.from_pretrained(SD_DIR, subfolder="tokenizer")


def load_text(family, ckpt=SDXL_CKPT):
    """-> (tokenizer, tuple of text encoders)"""
    if family == "sd15":
        return load_tokenizer(), (_ready(_sd15_part(CLIPTextModel, "text_encoder", "model.safetensors"), DTYPE),)
    ckpt = _single_file(ckpt)
    clip_l = _load_text_weights(CLIPTextModel(CLIPTextConfig(**CLIP_L_CONFIG)),
                                _read_weights(ckpt, CLIP_L_PREFIX, strip=True), "CLIP-L")
    clip_g = _load_text_weights(CLIPTextModelWithProjection(CLIPTextConfig(**CLIP_G_CONFIG)),
                                _openclip_to_transformers(_read_weights(ckpt, CLIP_G_PREFIX, strip=True)), "CLIP-G")
    return load_tokenizer(), (_ready(clip_l, DTYPE), _ready(clip_g, DTYPE))


def load_vae(family, ckpt=SDXL_CKPT):
    if family == "sd15":
        return _ready(_sd15_part(AutoencoderKL, "vae", "diffusion_pytorch_model.safetensors"), DTYPE)
    vae = AutoencoderKL.from_single_file(_read_weights(_single_file(ckpt), VAE_PREFIX), config=_sdxl_config_dir(),
                                         subfolder="vae", torch_dtype=torch.float32, local_files_only=True)
    return _ready(vae, torch.float32)


def load_unet(family, ckpt=SDXL_CKPT):
    if family == "sd15":
        return _ready(_sd15_part(UNet2DConditionModel, "unet", "diffusion_pytorch_model.safetensors"), DTYPE)
    unet = UNet2DConditionModel.from_single_file(_read_weights(_single_file(ckpt), UNET_PREFIX),
                                                 config=_sdxl_config_dir(), subfolder="unet",
                                                 torch_dtype=DTYPE, local_files_only=True)
    return _ready(unet, DTYPE)
