"""GraphSAGE (Hamilton et al. 2017) with mean aggregation."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class SageConv(nn.Module):
    """h_i' = W_self h_i + W_neigh * mean_{j in N(i)} h_j."""
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.w_self = nn.Linear(in_dim, out_dim)
        self.w_neigh = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x, adj):
        # adj: (N, N) binary adjacency WITHOUT self loops needed
        neigh_sum = adj @ x
        deg = adj.sum(-1, keepdim=True).clamp(min=1.0)
        neigh_mean = neigh_sum / deg
        h = self.w_self(x) + self.w_neigh(neigh_mean)
        return self.norm(F.relu(h))


class GraphSAGE(nn.Module):
    def __init__(self, in_dim: int = 4, hidden_dim: int = 16, num_classes: int = 3):
        super().__init__()
        self.conv1 = SageConv(in_dim, hidden_dim)
        self.conv2 = SageConv(hidden_dim, num_classes)

    def forward(self, x, adj):
        h = self.conv1(x, adj)
        return self.conv2(h, adj)


def build_model(config: Config = None) -> GraphSAGE:
    if config is None:
        config = get_config("smoke")
    return GraphSAGE(in_dim=config.model_kwargs.get("in_dim", 4),
                     hidden_dim=config.model_kwargs.get("hidden_dim", 16),
                     num_classes=config.model_kwargs.get("num_classes", 3))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    print("GraphSAGE out:", m(torch.randn(8, 4), torch.eye(8)).shape)
