"""Graph Attention Network (Veličković et al. 2018)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class GATLayer(nn.Module):
    """Single-head GAT: e_ij = LeakyReLU(a_l^T W h_i + a_r^T W h_j)."""
    def __init__(self, in_dim: int, out_dim: int, negative_slope: float = 0.2):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.attn_l = nn.Linear(out_dim, 1, bias=False)
        self.attn_r = nn.Linear(out_dim, 1, bias=False)
        self.leaky = nn.LeakyReLU(negative_slope)

    def forward(self, x, adj):
        # x: (N, F), adj: (N, N) adjacency (may be 0/1 or weights; >0 = edge)
        h = self.W(x)  # (N, out)
        N = h.size(0)
        e = self.leaky(self.attn_l(h) + self.attn_r(h).t())  # (N, N)
        mask = (adj > 0)
        # self-loops
        mask = mask | torch.eye(N, dtype=torch.bool, device=x.device)
        e = e.masked_fill(~mask, -1e9)
        alpha = F.softmax(e, dim=-1)
        return alpha @ h, alpha


class GAT(nn.Module):
    def __init__(self, in_dim: int = 4, hidden_dim: int = 16, num_classes: int = 3):
        super().__init__()
        self.layer1 = GATLayer(in_dim, hidden_dim)
        self.layer2 = GATLayer(hidden_dim, num_classes)

    def forward(self, x, adj):
        h, alpha1 = self.layer1(x, adj)
        h = F.elu(h)
        out, alpha2 = self.layer2(h, adj)
        return out, alpha1

    def predict(self, x, adj):
        return self.forward(x, adj)[0]


def build_model(config: Config = None) -> GAT:
    if config is None:
        config = get_config("smoke")
    return GAT(in_dim=config.model_kwargs.get("in_dim", 4),
               hidden_dim=config.model_kwargs.get("hidden_dim", 16),
               num_classes=config.model_kwargs.get("num_classes", 3))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    out, alpha = m(torch.randn(8, 4), torch.eye(8))
    print("GAT out:", out.shape, "attention:", alpha.shape)
