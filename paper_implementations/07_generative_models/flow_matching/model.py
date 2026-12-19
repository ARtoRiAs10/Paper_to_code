"""Conditional Flow Matching (Lipman et al. 2023).

Linear interpolation path: x_t = (1 - t) x_0 + t x_1,  x_0 ~ N(0, I)
Target velocity:          u_t = x_1 - x_0
Loss:                     || v_theta(x_t, t) - (x_1 - x_0) ||^2
Sampling:                 Euler integration of dx/dt = v_theta(x, t) from t=0 to 1.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class VelocityMLP(nn.Module):
    def __init__(self, dim: int = 32, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 1, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x, t):
        if t.dim() == 0:
            t = t.expand(x.size(0))
        return self.net(torch.cat([x, t.unsqueeze(-1)], dim=-1))


class FlowMatching(nn.Module):
    def __init__(self, dim: int = 32, hidden: int = 64):
        super().__init__()
        self.dim = dim
        self.velocity = VelocityMLP(dim, hidden)

    @staticmethod
    def interpolate(x0, x1, t):
        t = t.view(-1, 1)
        return (1 - t) * x0 + t * x1, (x1 - x0)

    def forward(self, x1):
        """Training loss on a batch of target samples x1."""
        B = x1.size(0)
        x0 = torch.randn_like(x1)
        t = torch.rand(B, device=x1.device)
        x_t, target_v = self.interpolate(x0, x1, t)
        pred_v = self.velocity(x_t, t)
        return F.mse_loss(pred_v, target_v)

    @torch.no_grad()
    def sample(self, n: int, steps: int = 20, device=None, x0=None):
        device = device or next(self.parameters()).device
        if x0 is None:
            x0 = torch.randn(n, self.dim, device=device)
        x = x0.clone()
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((n,), i * dt, device=device)
            x = x + dt * self.velocity(x, t)
        return x


def build_model(config: Config = None) -> FlowMatching:
    if config is None:
        config = get_config("smoke")
    return FlowMatching(dim=config.model_kwargs.get("dim", 32),
                        hidden=config.model_kwargs.get("hidden", 64))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    print("FM loss:", float(m(torch.randn(4, 32))), "sample:", m.sample(2).shape)
