"""Sec. 3.4: encode photos (VAE) and captions (text encoders) for SD1.5 and SDXL.
"""
import numpy as np
import torch
from PIL import Image


def load_photo(path, crop, size):
    """Crops to the 2:3 box, resizes to the model's size, and scales the pixels to the -1 to 1."""
    x0, y0, w, h = crop
    with Image.open(path) as im:
        im = im.convert("RGB").crop((x0, y0, x0 + w, y0 + h)).resize(size, Image.LANCZOS)
    x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 127.5 - 1.0)
    return x.permute(2, 0, 1).unsqueeze(0)


@torch.no_grad()
def encode_image(vae, image):
    """run the photo through the VAE to get the latent. Both are 4 channels at 1/8 size.
    Note: Falls back to tiled encoding if the whole image does not fit on the GPU. Just in case.
    """
    image = image.to(vae.device, vae.dtype)
    try:
        dist = vae.encode(image).latent_dist
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        vae.enable_tiling()
        dist = vae.encode(image).latent_dist
        vae.disable_tiling()
        print("tild VAE encode")
    return dist.mean * vae.config.scaling_factor


def _token_ids(tokenizer, text):
    """-> (ids (1, 77) padded with the end-of-text token, number of real tokens include start and end)."""
    n_used = len(tokenizer(text, truncation=True, max_length=tokenizer.model_max_length).input_ids)
    ids = tokenizer(text, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids
    return ids, n_used


@torch.no_grad()
def encode_prompt_sd15(tokenizer, text_encoder, text):
    """runs SD1.5's CLIP-L, giving (1, 77, 768) numbers.
    The tokenizer pads with the end-of-text token
    """
    ids, _ = _token_ids(tokenizer, text)
    return text_encoder(ids.to(text_encoder.device))[0]


@torch.no_grad()
def encode_prompt_sdxl(tokenizer, clip_l, clip_g, text):
    """runs SDXL's two encoders, CLIP-L and CLIP-G. 
    It joins their second-to-last layers into (1, 77, 2048), and also returns CLIP-G's pooled (1, 1280) number summary
    """
    if not text:
        width = clip_l.config.hidden_size + clip_g.config.hidden_size   # 768 + 1280
        return (torch.zeros(1, tokenizer.model_max_length, width, dtype=clip_l.dtype, device=clip_l.device),
                torch.zeros(1, clip_g.config.projection_dim, dtype=clip_l.dtype, device=clip_l.device))
    ids, n_used = _token_ids(tokenizer, text)
    ids_g = ids.clone()
    ids_g[0, n_used:] = 0
    out_l = clip_l(ids.to(clip_l.device), output_hidden_states=True)
    out_g = clip_g(ids_g.to(clip_g.device), output_hidden_states=True)
    tokens = torch.cat([out_l.hidden_states[-2], out_g.hidden_states[-2]], dim=-1)
    return tokens, out_g.text_embeds


def sdxl_time_ids(width, height):
    """SDXL also takes 6 size numbers (time_ids): original = target = generation size, no crop"""
    return torch.tensor([[height, width, 0, 0, height, width]], dtype=torch.float32)


def check_finite(name, x):
    if not torch.isfinite(x).all():
        raise FloatingPointError(f"AHA")
    return x
