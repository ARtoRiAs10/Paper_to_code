"""N-BEATS (Oreshkin et al. 2020)."""
from __future__ import annotations
import math
import torch
import torch.nn as nn

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


def trend_basis(length: int, degree: int) -> torch.Tensor:
    """Polynomial trend basis matrix (length, degree)."""
    t = torch.linspace(-1.0, 1.0, length).unsqueeze(1)
    powers = torch.arange(degree).float().unsqueeze(0)
    return t ** powers


class NBeatsBlock(nn.Module):
    def __init__(self, input_len: int, output_len: int, hidden: int = 32,
                 num_layers: int = 2, basis_dim: int = 4, basis: str = "generic"):
        super().__init__()
        layers = [nn.Linear(input_len, hidden), nn.ReLU()]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.ReLU()]
        self.fc = nn.Sequential(*layers)
        self.theta_b = nn.Linear(hidden, basis_dim)
        self.theta_f = nn.Linear(hidden, basis_dim)
        self.basis_dim = basis_dim
        if basis == "trend":
            self.register_buffer("B_b", trend_basis(input_len, basis_dim))
            self.register_buffer("B_f", trend_basis(output_len, basis_dim))
        else:
            # fixed generic basis (orthonormal-ish cosines) for both back/forecast
            def generic(length):
                k = torch.arange(basis_dim).float().unsqueeze(0)
                t = torch.linspace(0, math.pi, length).unsqueeze(1)
                return torch.cos(t * k) / math.sqrt(length)
            self.register_buffer("B_b", generic(input_len))
            self.register_buffer("B_f", generic(output_len))

    def forward(self, x):
        h = self.fc(x)
        backcast = self.theta_b(h) @ self.B_b.t()
        forecast = self.theta_f(h) @ self.B_f.t()
        return backcast, forecast


class NBeats(nn.Module):
    def __init__(self, input_len: int = 24, output_len: int = 12, hidden: int = 32,
                 num_blocks: int = 2, basis_dim: int = 4, basis: str = "generic"):
        super().__init__()
        self.blocks = nn.ModuleList([
            NBeatsBlock(input_len, output_len, hidden, basis_dim=basis_dim, basis=basis)
            for _ in range(num_blocks)
        ])

    def forward(self, x):
        residual = x
        forecast_total = 0.0
        for blk in self.blocks:
            backcast, forecast = blk(residual)
            residual = residual - backcast
            forecast_total = forecast_total + forecast
        return forecast_total


def build_model(config: Config = None) -> NBeats:
    if config is None:
        config = get_config("smoke")
    kw = config.model_kwargs
    return NBeats(input_len=kw.get("input_len", 24), output_len=kw.get("output_len", 12),
                  hidden=kw.get("hidden", 32), num_blocks=kw.get("num_blocks", 2),
                  basis_dim=kw.get("basis_dim", 4), basis=kw.get("basis", "generic"))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    print("N-BEATS:", m(torch.randn(4, 24)).shape)
