"""Swin Transformer (Liu et al. 2021) — compact implementation."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


def window_partition(x, window_size: int):
    """(B, H, W, C) -> (B*num_windows, ws*ws, C)."""
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size * window_size, C)
    return windows


def window_reverse(windows, window_size: int, H: int, W: int):
    """(B*num_windows, ws*ws, C) -> (B, H, W, C)."""
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


class WindowAttention(nn.Module):
    def __init__(self, dim: int, window_size: int = 4, num_heads: int = 2):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads))
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        coords = torch.stack(torch.meshgrid(
            torch.arange(window_size), torch.arange(window_size), indexing="ij"))
        coords = coords.flatten(1)
        rel = coords[:, :, None] - coords[:, None, :]
        rel = rel.permute(1, 2, 0)
        rel = rel + window_size - 1
        rel[:, :, 0] *= 2 * window_size - 1
        self.register_buffer("relative_position_index", rel.sum(-1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scale = self.head_dim ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)]
        bias = bias.view(N, N, self.num_heads).permute(2, 0, 1).unsqueeze(0)
        attn = attn + bias
        attn = self.softmax(attn)
        out = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj(out)


class SwinBlock(nn.Module):
    def __init__(self, dim: int, window_size: int = 4, num_heads: int = 2, shift: bool = False,
                 mlp_ratio: int = 4):
        super().__init__()
        self.window_size = window_size
        self.shift_size = window_size // 2 if shift else 0
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(),
                                 nn.Linear(dim * mlp_ratio, dim))

    def forward(self, x, H, W):
        B, L, C = x.shape
        shortcut = x
        x = self.norm1(x).view(B, H, W, C)
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        windows = window_partition(x, self.window_size)
        attn = self.attn(windows)
        x = window_reverse(attn, self.window_size, H, W)
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        x = shortcut + x.reshape(B, L, C)
        x = x + self.mlp(self.norm2(x))
        return x


class PatchMerging(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x, H, W):
        B, L, C = x.shape
        x = x.view(B, H, W, C)
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], dim=-1).view(B, -1, 4 * C)
        x = self.norm(x)
        return self.reduction(x), H // 2, W // 2


class SwinTransformer(nn.Module):
    def __init__(self, image_size: int = 32, patch_size: int = 4, in_channels: int = 3,
                 num_classes: int = 10, dim: int = 32, depths=(1, 1), num_heads: int = 2,
                 window_size: int = 4):
        super().__init__()
        self.patch_embed = nn.Conv2d(in_channels, dim, patch_size, patch_size)
        self.grid = image_size // patch_size
        self.layers = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        cur_dim = dim
        for stage, d in enumerate(depths):
            blocks = [SwinBlock(cur_dim, window_size, num_heads, shift=(i % 2 == 1))
                      for i in range(d)]
            self.layers.append(nn.ModuleList(blocks))
            if stage < len(depths) - 1:
                self.downsamples.append(PatchMerging(cur_dim))
                cur_dim *= 2
        self.out_dim = cur_dim
        self.norm = nn.LayerNorm(cur_dim)
        self.head = nn.Linear(cur_dim, num_classes)

    def forward(self, images):
        B = images.size(0)
        x = self.patch_embed(images)                  # (B, C, H, W)
        H = W = self.grid
        x = x.flatten(2).transpose(1, 2)              # (B, L, C)
        for stage_idx, blocks in enumerate(self.layers):
            for blk in blocks:
                x = blk(x, H, W)
            if stage_idx < len(self.downsamples):
                x, H, W = self.downsamples[stage_idx](x, H, W)
        x = self.norm(x).mean(dim=1)
        return self.head(x)


def build_model(config: Config = None) -> SwinTransformer:
    if config is None:
        config = get_config("smoke")
    kw = config.model_kwargs
    return SwinTransformer(image_size=kw.get("image_size", 32),
                           patch_size=kw.get("patch_size", 4),
                           num_classes=kw.get("num_classes", 10),
                           dim=kw.get("dim", 32), depths=kw.get("depths", (1, 1)),
                           num_heads=kw.get("num_heads", 2),
                           window_size=kw.get("window_size", 4))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    print("Swin:", m(torch.randn(2, 3, 32, 32)).shape)
