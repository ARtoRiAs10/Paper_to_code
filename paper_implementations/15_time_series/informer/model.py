"""Informer — ProbSparse attention time-series transformer (Zhou et al. 2021)."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


def prob_sparse_attention(q, k, v, factor: float = 5.0):
    """ProbSparse attention: compute attention only for top-u 'active' queries.

    q,k,v: (B, H, L, D). u = min(L, max(1, ceil(factor * log L))).
    Non-selected queries receive the mean value vector.
    Returns (out, top_indices, u).
    """
    B, H, L, D = q.shape
    scores = q @ k.transpose(-2, -1) / math.sqrt(D)  # (B,H,L,L)
    # sparsity score M(q_i, K) = max_j S_ij - mean_j S_ij
    sparsity = scores.max(dim=-1).values - scores.mean(dim=-1)  # (B,H,L)
    u = min(L, max(1, int(math.ceil(factor * math.log(max(L, 2))))))
    top_idx = sparsity.topk(u, dim=-1).indices  # (B,H,u)
    sel_scores = scores.gather(2, top_idx.unsqueeze(-1).expand(-1, -1, -1, L))
    attn = F.softmax(sel_scores, dim=-1)
    sel_out = attn @ v  # (B,H,u,D)
    mean_v = v.mean(dim=2, keepdim=True).expand(-1, -1, L, -1).clone()
    mean_v.scatter_(2, top_idx.unsqueeze(-1).expand(-1, -1, -1, D), sel_out)
    return mean_v, top_idx, u


class InformerLayer(nn.Module):
    def __init__(self, d_model: int = 16, n_heads: int = 2, dropout: float = 0.0,
                 factor: float = 5.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.factor = factor
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 4), nn.GELU(),
                                 nn.Linear(d_model * 4, d_model))

    def forward(self, x):
        B, L, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out, _, u = prob_sparse_attention(q, k, v, self.factor)
        out = out.transpose(1, 2).contiguous().view(B, L, C)
        x = x + self.proj(out)
        x = x + self.ffn(self.norm2(x))
        return x


class Informer(nn.Module):
    def __init__(self, seq_len: int = 32, horizon: int = 8, d_model: int = 16,
                 n_heads: int = 2, n_layers: int = 1, factor: float = 5.0):
        super().__init__()
        self.seq_len = seq_len
        self.horizon = horizon
        self.value_proj = nn.Linear(1, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.layers = nn.ModuleList([
            InformerLayer(d_model, n_heads, factor=factor) for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(seq_len * d_model, horizon)

    def forward(self, x):
        """x: (B, seq_len) -> (B, horizon)."""
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        h = self.value_proj(x) + self.pos_embed[:, :x.size(1), :]
        for layer in self.layers:
            h = layer(h)
        h = self.norm(h).reshape(x.size(0), -1)
        return self.head(h)


def build_model(config: Config = None) -> Informer:
    if config is None:
        config = get_config("smoke")
    kw = config.model_kwargs
    return Informer(seq_len=kw.get("seq_len", 32), horizon=kw.get("horizon", 8),
                    d_model=kw.get("d_model", 16), n_heads=kw.get("n_heads", 2),
                    n_layers=kw.get("n_layers", 1), factor=kw.get("factor", 5.0))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    print("Informer:", m(torch.randn(4, 32)).shape)
