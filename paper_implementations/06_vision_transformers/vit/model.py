"""Vision Transformer (Dosovitskiy et al. 2020)."""
from __future__ import annotations
import torch
import torch.nn as nn

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class PatchEmbed(nn.Module):
    """Split image into non-overlapping patches and linearly embed them."""
    def __init__(self, image_size: int = 32, patch_size: int = 8,
                 in_channels: int = 3, embed_dim: int = 64):
        super().__init__()
        assert image_size % patch_size == 0, "image_size must be divisible by patch_size"
        self.grid = image_size // patch_size
        self.num_patches = self.grid * self.grid
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)               # (B, D, g, g)
        x = x.flatten(2).transpose(1, 2)  # (B, N, D)
        return x


class ViT(nn.Module):
    def __init__(self, image_size: int = 32, patch_size: int = 8, in_channels: int = 3,
                 num_classes: int = 10, embed_dim: int = 64, depth: int = 2,
                 num_heads: int = 4, mlp_dim: int = 128, dropout: float = 0.0):
        super().__init__()
        self.patch_embed = PatchEmbed(image_size, patch_size, in_channels, embed_dim)
        n = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)
        self.pos_drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=mlp_dim,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, images):
        B = images.size(0)
        x = self.patch_embed(images)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        x = self.pos_drop(x)
        x = self.encoder(x)
        x = self.norm(x)
        return self.head(x[:, 0])

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())


def build_model(config: Config = None) -> ViT:
    if config is None:
        config = get_config("smoke")
    return ViT(image_size=config.model_kwargs.get("image_size", 32),
               patch_size=config.model_kwargs.get("patch_size", 8),
               num_classes=config.model_kwargs.get("num_classes", 10),
               embed_dim=config.model_kwargs.get("embed_dim", 64),
               depth=config.model_kwargs.get("depth", 2),
               num_heads=config.model_kwargs.get("num_heads", 4),
               mlp_dim=config.model_kwargs.get("mlp_dim", 128))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    y = m(torch.randn(4, 3, 32, 32))
    print("ViT out:", y.shape, "params:", m.get_num_params())
