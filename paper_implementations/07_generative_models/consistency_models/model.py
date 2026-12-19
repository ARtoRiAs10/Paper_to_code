"""Consistency Models (Song et al. 2023) — simplified continuous-time formulation.

A consistency model f_theta(x, t) maps noisy x at noise level t to the data.
We use the simple variance-preserving path x_t = x + t * eps with t in [t_min, T].
Boundary: f_theta(x, t_min) = x (skip connection).
Consistency training loss: || f_theta(x_{t_{n+1}}, t_{n+1}) - f_theta_target(x_{t_n}, t_n) ||^2
where x_{t_n} is obtained by adding the same noise direction to x_{t_{n+1}},
and the target uses stop-gradient.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class ConsistencyNet(nn.Module):
    """f_theta(x, t) = c_skip(t) * x + c_out(t) * F_theta(x, t)."""
    def __init__(self, dim: int = 32, hidden: int = 64, t_min: float = 0.01, t_max: float = 1.0):
        super().__init__()
        self.dim = dim
        self.t_min, self.t_max = t_min, t_max
        self.net = nn.Sequential(
            nn.Linear(dim + 1, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x, t):
        if t.dim() == 0:
            t = t.expand(x.size(0))
        c_skip = self.t_min ** 2 / (t ** 2 + self.t_min ** 2)
        c_out = t * self.t_min / torch.sqrt(t ** 2 + self.t_min ** 2)
        f = self.net(torch.cat([x, t.unsqueeze(-1)], dim=-1))
        return c_skip.view(-1, 1) * x + c_out.view(-1, 1) * f


class ConsistencyModel(nn.Module):
    def __init__(self, dim: int = 32, hidden: int = 64, noise_levels: int = 10):
        super().__init__()
        self.dim = dim
        self.noise_levels = noise_levels
        self.model = ConsistencyNet(dim, hidden)

    def forward(self, x, t):
        return self.model(x, t)

    def consistency_loss(self, x_data):
        """Discretised consistency training loss (N noise levels)."""
        B = x_data.size(0)
        device = x_data.device
        N = self.noise_levels
        # sample adjacent noise levels t_n < t_{n+1} from [t_min, t_max]
        t_min, t_max = self.model.t_min, self.model.t_max
        n = torch.randint(1, N, (B,), device=device).float() / N
        t_next = t_min + (t_max - t_min) * (n + 1.0 / N)
        t_cur = t_min + (t_max - t_min) * n
        eps = torch.randn_like(x_data)
        x_next = x_data + t_next.view(-1, 1) * eps
        x_cur = x_next + (t_cur - t_next).view(-1, 1) * eps
        pred_next = self.model(x_next, t_next)
        with torch.no_grad():
            target = self.model(x_cur, t_cur)
        return F.mse_loss(pred_next, target)

    @torch.no_grad()
    def one_step_sample(self, n: int, device=None):
        device = device or next(self.parameters()).device
        x = torch.randn(n, self.dim, device=device) * self.model.t_max
        t = torch.full((n,), self.model.t_max, device=device)
        return self.model(x, t)

    @torch.no_grad()
    def multistep_sample(self, n: int, steps: int = 4, device=None):
        device = device or next(self.parameters()).device
        t_min, t_max = self.model.t_min, self.model.t_max
        x = torch.randn(n, self.dim, device=device) * t_max
        times = torch.linspace(t_max, t_min, steps + 1, device=device)
        for i in range(steps):
            t = torch.full((n,), times[i], device=device)
            x = self.model(x, t)
            if i < steps - 1:
                # re-noise to next level
                x = x + times[i + 1] * torch.randn_like(x)
        return x


def build_model(config: Config = None) -> ConsistencyModel:
    if config is None:
        config = get_config("smoke")
    return ConsistencyModel(dim=config.model_kwargs.get("dim", 32),
                            hidden=config.model_kwargs.get("hidden", 64))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    loss = m.consistency_loss(torch.randn(4, 32))
    print("consistency loss:", float(loss), "one-step:", m.one_step_sample(2).shape)
