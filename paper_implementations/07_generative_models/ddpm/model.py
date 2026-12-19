"""DDPM: Denoising Diffusion Probabilistic Models (Ho et al. 2020).

Minimal MLP denoiser over flattened images with the exact DDPM forward
process q(x_t | x_0), noise-prediction objective, and ancestral sampling.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02):
    return torch.linspace(beta_start, beta_end, timesteps)


def timestep_embedding(t: torch.Tensor, dim: int):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / max(half - 1, 1))
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class MLPDenoiser(nn.Module):
    def __init__(self, input_dim: int = 64, hidden_dim: int = 64, time_dim: int = 16):
        super().__init__()
        self.time_dim = time_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim + time_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x, t):
        t_emb = timestep_embedding(t, self.time_dim)
        h = torch.cat([x, t_emb], dim=-1)
        return self.net(h)


class DDPM(nn.Module):
    def __init__(self, input_dim: int = 64, hidden_dim: int = 64, timesteps: int = 20,
                 image_size: int = 8):
        super().__init__()
        self.input_dim = input_dim
        self.timesteps = timesteps
        self.image_size = image_size
        self.denoiser = MLPDenoiser(input_dim, hidden_dim)
        betas = linear_beta_schedule(timesteps)
        alphas = 1.0 - betas
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", torch.cumprod(alphas, dim=0))
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(self.alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1 - self.alphas_cumprod))

    def q_sample(self, x0, t, noise):
        """Closed form x_t = sqrt(a_bar_t) x0 + sqrt(1-a_bar_t) eps."""
        s1 = self.sqrt_alphas_cumprod[t].view(-1, 1)
        s2 = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)
        return s1 * x0 + s2 * noise

    def forward(self, x0):
        """Training loss: predict the noise added at a random timestep."""
        x0 = x0.reshape(x0.size(0), -1)
        B = x0.size(0)
        t = torch.randint(0, self.timesteps, (B,), device=x0.device)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        pred = self.denoiser(x_t, t)
        return F.mse_loss(pred, noise)

    @torch.no_grad()
    def p_sample(self, x_t, t_index: int):
        t = torch.full((x_t.size(0),), t_index, dtype=torch.long, device=x_t.device)
        eps = self.denoiser(x_t, t)
        alpha = self.alphas[t_index]
        alpha_bar = self.alphas_cumprod[t_index]
        beta = self.betas[t_index]
        mean = (x_t - (beta / torch.sqrt(1 - alpha_bar)) * eps) / torch.sqrt(alpha)
        if t_index == 0:
            return mean
        return mean + torch.sqrt(beta) * torch.randn_like(x_t)

    @torch.no_grad()
    def sample(self, n: int, device=None):
        device = device or self.betas.device
        x = torch.randn(n, self.input_dim, device=device)
        for t in reversed(range(self.timesteps)):
            x = self.p_sample(x, t)
        return x.reshape(n, 1, self.image_size, self.image_size)


def build_model(config: Config = None) -> DDPM:
    if config is None:
        config = get_config("smoke")
    size = config.model_kwargs.get("image_size", 8)
    return DDPM(input_dim=size * size,
                hidden_dim=config.model_kwargs.get("hidden_dim", 64),
                timesteps=config.model_kwargs.get("timesteps", 20),
                image_size=size)


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    loss = m(torch.rand(4, 1, 8, 8))
    print("DDPM loss:", float(loss), "sample:", m.sample(2).shape)
