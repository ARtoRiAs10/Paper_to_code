"""Diffusion Transformer (DiT, Peebles & Xie 2023)."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


def sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / max(half - 1, 1))
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class DiTBlock(nn.Module):
    """Transformer block with adaLN-Zero conditioning on (shift, scale, gate)."""
    def __init__(self, dim: int, num_heads: int = 2, mlp_ratio: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(),
                                 nn.Linear(dim * mlp_ratio, dim))
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        nn.init.zeros_(self.adaLN[-1].weight); nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x, c):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaLN(c).chunk(6, dim=-1)
        h = self.norm1(x) * (1 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate1.unsqueeze(1) * h
        h = self.norm2(x) * (1 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
        x = x + gate2.unsqueeze(1) * self.mlp(h)
        return x


class DiT(nn.Module):
    def __init__(self, image_size: int = 8, patch_size: int = 4, in_channels: int = 1,
                 dim: int = 32, depth: int = 2, num_heads: int = 2):
        super().__init__()
        assert image_size % patch_size == 0
        self.grid = image_size // patch_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.patchify = nn.Conv2d(in_channels, dim, patch_size, patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.grid * self.grid, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.t_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([DiTBlock(dim, num_heads) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(dim)
        self.final_linear = nn.Linear(dim, patch_size * patch_size * in_channels)
        nn.init.zeros_(self.final_linear.weight); nn.init.zeros_(self.final_linear.bias)
        self.dim = dim

    def forward(self, x, t=None):
        """Predict noise for noisy images x at timesteps t -> same shape as x."""
        B, C, H, W = x.shape
        if t is None:
            t = torch.zeros(B, dtype=torch.long, device=x.device)
        tokens = self.patchify(x).flatten(2).transpose(1, 2)  # (B, N, dim)
        tokens = tokens + self.pos_embed[:, :tokens.size(1), :]
        if t.dtype in (torch.long, torch.int):
            t_emb = sinusoidal_embedding(t, self.dim)
        else:
            t_emb = t
        c = self.t_mlp(t_emb)
        for blk in self.blocks:
            tokens = blk(tokens, c)
        tokens = self.final_norm(tokens)
        out = self.final_linear(tokens)  # (B, N, p*p*C)
        out = out.reshape(B, self.grid, self.grid, self.patch_size, self.patch_size, C)
        out = out.permute(0, 5, 1, 3, 2, 4).reshape(B, C, H, W)
        return out


def build_model(config: Config = None) -> DiT:
    if config is None:
        config = get_config("smoke")
    kw = config.model_kwargs
    return DiT(image_size=kw.get("image_size", 8), patch_size=kw.get("patch_size", 4),
               in_channels=kw.get("in_channels", 1), dim=kw.get("dim", 32),
               depth=kw.get("depth", 2), num_heads=kw.get("num_heads", 2))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    x = torch.randn(2, 1, 8, 8)
    t = torch.rand(2)
    print("DiT out:", m(x, t).shape)
