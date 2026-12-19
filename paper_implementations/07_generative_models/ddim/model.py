"""DDIM: deterministic non-Markovian diffusion sampling (Song et al. 2020)."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class MLPDenoiser(nn.Module):
    def __init__(self, input_dim: int = 64, hidden_dim: int = 64, time_dim: int = 16):
        super().__init__()
        self.time_dim = time_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim + time_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def _t_emb(self, t):
        half = self.time_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / max(half - 1, 1))
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def forward(self, x, t):
        return self.net(torch.cat([x, self._t_emb(t)], dim=-1))


class DDIM(nn.Module):
    def __init__(self, input_dim: int = 64, hidden_dim: int = 64, timesteps: int = 20,
                 image_size: int = 8):
        super().__init__()
        self.input_dim = input_dim
        self.timesteps = timesteps
        self.image_size = image_size
        self.denoiser = MLPDenoiser(input_dim, hidden_dim)
        betas = torch.linspace(1e-4, 0.02, timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)

    def q_sample(self, x0, t, noise):
        a = self.alphas_cumprod[t].view(-1, 1)
        return torch.sqrt(a) * x0 + torch.sqrt(1 - a) * noise

    def forward(self, x0):
        x0 = x0.reshape(x0.size(0), -1)
        B = x0.size(0)
        t = torch.randint(0, self.timesteps, (B,), device=x0.device)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        return F.mse_loss(self.denoiser(x_t, t), noise)

    @torch.no_grad()
    def ddim_sample(self, n: int, steps: int = 5, eta: float = 0.0, device=None, x=None):
        """DDIM reverse process with strided timestep sub-sequence.

        eta=0: deterministic; eta=1 recovers DDPM-like stochastic sampling.
        """
        device = device or self.alphas_cumprod.device
        if x is None:
            x = torch.randn(n, self.input_dim, device=device)
        seq = torch.linspace(self.timesteps - 1, 0, steps + 1).long().tolist()
        for i in range(steps):
            t_cur, t_prev = seq[i], seq[i + 1]
            t = torch.full((n,), t_cur, dtype=torch.long, device=device)
            eps = self.denoiser(x, t)
            a_bar = self.alphas_cumprod[t_cur]
            a_bar_prev = self.alphas_cumprod[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)
            x0_pred = (x - torch.sqrt(1 - a_bar) * eps) / torch.sqrt(a_bar)
            sigma = eta * torch.sqrt((1 - a_bar_prev) / (1 - a_bar) * (1 - a_bar / a_bar_prev))
            dir_xt = torch.sqrt(torch.clamp(1 - a_bar_prev - sigma ** 2, min=0.0)) * eps
            noise = torch.randn_like(x) if eta > 0 else 0.0
            x = torch.sqrt(a_bar_prev) * x0_pred + dir_xt + sigma * noise
        return x.reshape(n, 1, self.image_size, self.image_size)


def build_model(config: Config = None) -> DDIM:
    if config is None:
        config = get_config("smoke")
    size = config.model_kwargs.get("image_size", 8)
    return DDIM(input_dim=size * size,
                hidden_dim=config.model_kwargs.get("hidden_dim", 64),
                timesteps=config.model_kwargs.get("timesteps", 20),
                image_size=size)


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    print("DDIM sample:", m.ddim_sample(2, steps=5).shape)
