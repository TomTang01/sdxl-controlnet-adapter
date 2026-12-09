"""noise a clean latent to level t, with the same noise for SD1.5 and SDXL.
"""
import torch
import torch.nn.functional as F

N_TRAIN_STEPS, BETA_START, BETA_END = 1000, 0.00085, 0.012
_betas = torch.linspace(BETA_START ** 0.5, BETA_END ** 0.5, N_TRAIN_STEPS, dtype=torch.float64) ** 2
ALPHAS_CUMPROD = torch.cumprod(1.0 - _betas, dim=0)     # This is the ᾱ_t, t = 0 ... 999, hopefully you did not look for it in the latent or adapter scripts


# Idea: Here is how the noise is added (make_noise)
"""
The noise from the seed: ε is standard Normal noise drawn by a random generator started from the seed:
    - SDXL: ε, of size (4, 192, 128).
    - SD1.5: 2 * avgpool_/{2x2/}(ε), of size (4, 96, 64). It's the same pattern, still with variance 1.

The noise level t: the noisy latent is x_t = sqrt(ᾱ_t) · x_0 + sqrt(1 − ᾱ_t) · ε,
where x_0_ is the clean latent from the VAE. ᾱ_t tells how much of the image is left at step t. It is from Stable Diffusion's training schedule:

β_s = ( sqrt(0.00085) + (sqrt(0.012) - sqrt(0.00085)) · s/999 )^2 for s = 0 … 999
ᾱ_t = (1 - β_0)(1 - β_1) ⋯ (1 - β_t)

So β_s rises from 0.00085 to 0.012 (the "scaled linear" schedule), and ᾱ_t falls from almost 1 at t = 0 to about 0.005 at t = 999.
SD1.5 and SDXL share this schedule, so the same t means the same mix for both.

For example, at t = 408: sqrt(ᾱ_t) = 0.64 and sqrt(1 - ᾱ_t) = 0.77, so x_t is 0.64 * the image plus 0.77 * the noise.


And then add_noise(x_0, ε, t) mixes it with the clean latent:

x_t = sqrt(ᾱ_t) * x_0 + sqrt(1 - ᾱ_t) · ε
"""

def make_noise(seed, sdxl_latent_hw, family):
    """The sample's noise for `family`: (1, 4, h, w) float32."""
    gen = torch.Generator("cpu").manual_seed(int(seed))
    eps = torch.randn((1, 4, *sdxl_latent_hw), generator=gen, dtype=torch.float32)
    if family == "sdxl":
        return eps
    elif family == "sd15":
        return 2.0 * F.avg_pool2d(eps, 2)


def add_noise(x0, eps, t):
    """x_t for integer timesteps t, one per row of x0. Compute in float32."""
    t = torch.as_tensor(t, dtype=torch.long).reshape(-1)
    abar = ALPHAS_CUMPROD[t].to(torch.float32).view(-1, 1, 1, 1).to(x0.device)
    xt = abar.sqrt() * x0.float() + (1 - abar).sqrt() * eps.to(x0.device, torch.float32)
    return xt.to(x0.dtype)
