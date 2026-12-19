"""Graph Isomorphism Network (Xu et al. 2019)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class GINLayer(nn.Module):
    """h_i' = MLP((1 + eps) * h_i + sum_{j in N(i)} h_j)."""
    def __init__(self, in_dim: int, out_dim: int, learn_eps: bool = True):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1), requires_grad=learn_eps)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim), nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )

    def aggregate(self, x, adj):
        # adj: (N, N) adjacency (without self loops)
        return (1 + self.eps) * x + adj @ x

    def forward(self, x, adj):
        return self.mlp(self.aggregate(x, adj))


class GIN(nn.Module):
    def __init__(self, in_dim: int = 4, hidden_dim: int = 16, num_classes: int = 3,
                 num_layers: int = 2):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [num_classes]
        self.layers = nn.ModuleList([GINLayer(dims[i], dims[i + 1]) for i in range(num_layers)])
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

    def forward(self, x, adj):
        for i, layer in enumerate(self.layers):
            x = layer(x, adj)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        return x

    def graph_embedding(self, x, adj):
        """Sum readout of hidden node representations (permutation invariant)."""
        h = x
        for i, layer in enumerate(self.layers[:-1]):
            h = F.relu(layer(h, adj))
        return h.sum(dim=0)


def build_model(config: Config = None) -> GIN:
    if config is None:
        config = get_config("smoke")
    return GIN(in_dim=config.model_kwargs.get("in_dim", 4),
               hidden_dim=config.model_kwargs.get("hidden_dim", 16),
               num_classes=config.model_kwargs.get("num_classes", 3),
               num_layers=config.model_kwargs.get("num_layers", 2))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    x = torch.randn(6, 4); adj = (torch.rand(6, 6) > 0.6).float()
    adj = ((adj + adj.t()) > 0).float(); adj.fill_diagonal_(0)
    print("GIN out:", m(x, adj).shape, "graph emb:", m.graph_embedding(x, adj).shape)
