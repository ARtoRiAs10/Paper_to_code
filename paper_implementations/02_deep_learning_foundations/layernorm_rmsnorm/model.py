"""LayerNorm (Ba et al. 2016) and RMSNorm (Zhang & Sennrich 2019) from scratch."""
from __future__ import annotations
import torch
import torch.nn as nn

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class LayerNorm(nn.Module):
    """y = gamma * (x - mean) / sqrt(var + eps) + beta  (over last dims)."""
    def __init__(self, normalized_shape, eps: float = 1e-5):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(*self.normalized_shape))
        self.bias = nn.Parameter(torch.zeros(*self.normalized_shape))

    def forward(self, x):
        dims = tuple(range(-len(self.normalized_shape), 0))
        mean = x.mean(dim=dims, keepdim=True)
        var = x.var(dim=dims, unbiased=False, keepdim=True)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return x_hat * self.weight + self.bias


class RMSNorm(nn.Module):
    """y = gamma * x / sqrt(mean(x^2) + eps)  (no mean centering, no bias)."""
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class NormBlock(nn.Module):
    def __init__(self, dim: int = 32, hidden: int = 64, vocab: int = 16,
                 norm: str = "layernorm", eps: float = 1e-5):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.norm1 = (LayerNorm(hidden, eps) if norm == "layernorm"
                      else RMSNorm(hidden, eps))
        self.fc2 = nn.Linear(hidden, dim)
        self.norm2 = (LayerNorm(dim, eps) if norm == "layernorm"
                      else RMSNorm(dim, eps))

    def forward(self, ids):
        x = self.emb(ids)
        h = torch.relu(self.norm1(self.fc1(x)))
        return self.norm2(self.fc2(h))


def build_model(config: Config = None) -> NormBlock:
    if config is None:
        config = get_config("smoke")
    return NormBlock(dim=config.model_kwargs.get("dim", 32),
                     hidden=config.model_kwargs.get("hidden", 64),
                     vocab=config.model_kwargs.get("vocab", 16),
                     norm=config.model_kwargs.get("norm", "layernorm"),
                     eps=config.eps)


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    y = m(torch.randint(0, 16, (4, 8)))
    print("NormBlock output:", y.shape)
