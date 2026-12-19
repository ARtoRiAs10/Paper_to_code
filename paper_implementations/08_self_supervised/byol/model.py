"""BYOL (Grill et al. 2020)."""
from __future__ import annotations
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


def mlp(in_dim, hidden, out_dim):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                         nn.Linear(hidden, out_dim))


def byol_loss(p1: torch.Tensor, z2: torch.Tensor, p2: torch.Tensor, z1: torch.Tensor) -> torch.Tensor:
    """Symmetric negative cosine similarity: 2 - 2 cos(p, sg(z))."""
    p1 = F.normalize(p1, dim=-1); z2 = F.normalize(z2, dim=-1)
    p2 = F.normalize(p2, dim=-1); z1 = F.normalize(z1, dim=-1)
    return ((2 - 2 * (p1 * z2).sum(-1)).mean() + (2 - 2 * (p2 * z1).sum(-1)).mean()) / 2


def ema_update(online: nn.Module, target: nn.Module, tau: float = 0.996):
    with torch.no_grad():
        for p_on, p_tgt in zip(online.parameters(), target.parameters()):
            p_tgt.data.mul_(tau).add_(p_on.data, alpha=1 - tau)


class BYOL(nn.Module):
    def __init__(self, input_dim: int = 64, hidden_dim: int = 64, repr_dim: int = 32,
                 proj_dim: int = 16, tau: float = 0.996):
        super().__init__()
        self.tau = tau
        self.online_encoder = mlp(input_dim, hidden_dim, repr_dim)
        self.online_projector = mlp(repr_dim, hidden_dim, proj_dim)
        self.online_predictor = mlp(proj_dim, hidden_dim, proj_dim)
        self.target_encoder = copy.deepcopy(self.online_encoder)
        self.target_projector = copy.deepcopy(self.online_projector)
        for p in list(self.target_encoder.parameters()) + list(self.target_projector.parameters()):
            p.requires_grad_(False)

    def forward(self, x1, x2):
        p1 = self.online_predictor(self.online_projector(self.online_encoder(x1)))
        p2 = self.online_predictor(self.online_projector(self.online_encoder(x2)))
        with torch.no_grad():
            z1 = self.target_projector(self.target_encoder(x1))
            z2 = self.target_projector(self.target_encoder(x2))
        return byol_loss(p1, z2, p2, z1)

    @torch.no_grad()
    def update_target(self):
        ema_update(self.online_encoder, self.target_encoder, self.tau)
        ema_update(self.online_projector, self.target_projector, self.tau)

    def encode(self, x):
        return self.online_encoder(x)


def build_model(config: Config = None) -> BYOL:
    if config is None:
        config = get_config("smoke")
    return BYOL(input_dim=config.model_kwargs.get("input_dim", 64),
                hidden_dim=config.model_kwargs.get("hidden_dim", 64),
                repr_dim=config.model_kwargs.get("repr_dim", 32),
                proj_dim=config.model_kwargs.get("proj_dim", 16),
                tau=config.tau)


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    loss = m(torch.randn(4, 64), torch.randn(4, 64))
    print("BYOL loss:", float(loss))
