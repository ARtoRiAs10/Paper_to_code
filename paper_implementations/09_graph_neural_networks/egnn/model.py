"""E(n)-Equivariant Graph Neural Network (Satorras et al. 2021)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class EGNNLayer(nn.Module):
    """Equivariant message passing + coordinate update.

    m_ij = phi_m([h_i, h_j, ||x_i - x_j||^2])   (invariant)
    w_ij = softmax_j phi_inf(m_ij)               (invariant, masked by edges)
    x_i' = x_i + sum_j w_ij (x_i - x_j)          (equivariant)
    h_i' = h_i + phi_h([h_i, sum_j w_ij m_ij])   (invariant)
    """
    def __init__(self, h_dim: int, m_dim: int = 16, update_coords: bool = True):
        super().__init__()
        self.update_coords = update_coords
        self.phi_m = nn.Sequential(nn.Linear(2 * h_dim + 1, m_dim), nn.SiLU(),
                                   nn.Linear(m_dim, m_dim), nn.SiLU())
        self.phi_inf = nn.Sequential(nn.Linear(m_dim, m_dim), nn.SiLU(),
                                     nn.Linear(m_dim, 1))
        self.phi_h = nn.Sequential(nn.Linear(h_dim + m_dim, h_dim), nn.SiLU(),
                                   nn.Linear(h_dim, h_dim))

    def forward(self, h, x, adj):
        B, N, D = h.shape
        x_i = x.unsqueeze(1)  # (B,1,N,3)
        x_j = x.unsqueeze(2)  # (B,N,1,3)
        diff = x_i - x_j       # (B,N,N,3): x_i - x_j
        sq_dist = (diff ** 2).sum(-1, keepdim=True)  # (B,N,N,1)
        h_i = h.unsqueeze(1).expand(B, N, N, D)
        h_j = h.unsqueeze(2).expand(B, N, N, D)
        m_ij = self.phi_m(torch.cat([h_i, h_j, sq_dist], dim=-1))  # (B,N,N,M)
        w = self.phi_inf(m_ij).squeeze(-1)                          # (B,N,N)
        mask = (adj > 0) | torch.eye(N, dtype=torch.bool, device=h.device).unsqueeze(0)
        w = w.masked_fill(~mask, -1e9)
        w = F.softmax(w, dim=-1)
        m_i = torch.einsum("bij,bijm->bim", w, m_ij)
        h_new = h + self.phi_h(torch.cat([h, m_i], dim=-1))
        if self.update_coords:
            x_new = x + torch.einsum("bij,bijc->bic", w, diff)
        else:
            x_new = x
        return h_new, x_new


class EGNN(nn.Module):
    def __init__(self, in_dim: int = 4, hidden_dim: int = 16, m_dim: int = 16,
                 num_layers: int = 2, out_dim: int = 1):
        super().__init__()
        self.embed = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList([EGNNLayer(hidden_dim, m_dim) for _ in range(num_layers)])
        self.out = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
                                 nn.Linear(hidden_dim, out_dim))

    def forward(self, h, x, adj):
        h = self.embed(h)
        for layer in self.layers:
            h, x = layer(h, x, adj)
        return self.out(h), h, x


def build_model(config: Config = None) -> EGNN:
    if config is None:
        config = get_config("smoke")
    return EGNN(in_dim=config.model_kwargs.get("in_dim", 4),
                hidden_dim=config.model_kwargs.get("hidden_dim", 16),
                num_layers=config.model_kwargs.get("num_layers", 2))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    h = torch.randn(2, 5, 4); x = torch.randn(2, 5, 3); adj = torch.ones(2, 5, 5)
    out, h2, x2 = m(h, x, adj)
    print("EGNN out:", out.shape, "coords:", x2.shape)
