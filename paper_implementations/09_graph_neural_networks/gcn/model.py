"""Graph Convolutional Network (Kipf & Welling 2017)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


def normalize_adj(adj: torch.Tensor) -> torch.Tensor:
    """A_hat = D^-1/2 (A + I) D^-1/2."""
    n = adj.size(0)
    adj = adj + torch.eye(n, device=adj.device, dtype=adj.dtype)
    deg = adj.sum(dim=-1)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    return deg_inv_sqrt.unsqueeze(-1) * adj * deg_inv_sqrt.unsqueeze(0)


class GCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, adj_norm):
        # x: (N, in_dim), adj_norm: (N, N)
        return adj_norm @ self.linear(x)


class GCN(nn.Module):
    def __init__(self, in_dim: int = 4, hidden_dim: int = 16, num_classes: int = 3):
        super().__init__()
        self.layer1 = GCNLayer(in_dim, hidden_dim)
        self.layer2 = GCNLayer(hidden_dim, num_classes)

    def forward(self, x, adj):
        adj_norm = normalize_adj(adj)
        h = torch.relu(self.layer1(x, adj_norm))
        return self.layer2(h, adj_norm)


def build_model(config: Config = None) -> GCN:
    if config is None:
        config = get_config("smoke")
    return GCN(in_dim=config.model_kwargs.get("in_dim", 4),
               hidden_dim=config.model_kwargs.get("hidden_dim", 16),
               num_classes=config.model_kwargs.get("num_classes", 3))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    x = torch.randn(8, 4)
    adj = (torch.rand(8, 8) > 0.6).float()
    adj = ((adj + adj.t()) > 0).float()
    print("GCN out:", m(x, adj).shape)
