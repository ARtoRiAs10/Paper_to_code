"""SimCLR (Chen et al. 2020)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class Encoder(nn.Module):
    def __init__(self, input_dim: int = 64, hidden_dim: int = 64, repr_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, repr_dim))

    def forward(self, x):
        return self.net(x)


class ProjectionHead(nn.Module):
    def __init__(self, repr_dim: int = 32, hidden_dim: int = 32, proj_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(repr_dim, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, proj_dim))

    def forward(self, h):
        return self.net(h)


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.5) -> torch.Tensor:
    """Normalised temperature-scaled cross entropy (SimCLR Eq. 1)."""
    B = z1.size(0)
    z = torch.cat([F.normalize(z1, dim=-1), F.normalize(z2, dim=-1)], dim=0)  # (2B, D)
    sim = z @ z.t() / temperature
    mask = torch.eye(2 * B, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask, -1e9)
    targets = torch.cat([torch.arange(B, 2 * B, device=z.device),
                         torch.arange(0, B, device=z.device)], dim=0)
    return F.cross_entropy(sim, targets)


def augment(x: torch.Tensor, strength: float = 0.1, generator=None) -> torch.Tensor:
    """Toy augmentation: additive Gaussian noise + random sign flip."""
    noise = torch.randn(x.shape, generator=generator, device=x.device) * strength
    sign = torch.where(torch.rand(x.size(0), 1, generator=generator, device=x.device) > 0.5, 1.0, -1.0)
    return x * sign + noise


class SimCLR(nn.Module):
    def __init__(self, input_dim: int = 64, hidden_dim: int = 64, repr_dim: int = 32,
                 proj_dim: int = 16):
        super().__init__()
        self.encoder = Encoder(input_dim, hidden_dim, repr_dim)
        self.projector = ProjectionHead(repr_dim, hidden_dim, proj_dim)

    def forward(self, x1, x2, temperature: float = 0.5):
        h1, h2 = self.encoder(x1), self.encoder(x2)
        z1, z2 = self.projector(h1), self.projector(h2)
        return nt_xent_loss(z1, z2, temperature)

    def encode(self, x):
        return self.encoder(x)


def build_model(config: Config = None) -> SimCLR:
    if config is None:
        config = get_config("smoke")
    return SimCLR(input_dim=config.model_kwargs.get("input_dim", 64),
                  hidden_dim=config.model_kwargs.get("hidden_dim", 64),
                  repr_dim=config.model_kwargs.get("repr_dim", 32),
                  proj_dim=config.model_kwargs.get("proj_dim", 16))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    x1 = torch.randn(4, 64); x2 = torch.randn(4, 64)
    print("SimCLR loss:", float(m(x1, x2)))
