"""Segment Anything — compact promptable segmentation model (Kirillov et al. 2023)."""
from __future__ import annotations
import torch
import torch.nn as nn

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class PatchImageEncoder(nn.Module):
    def __init__(self, image_size: int = 16, patch_size: int = 4, in_channels: int = 3,
                 dim: int = 16):
        super().__init__()
        self.patch_embed = nn.Conv2d(in_channels, dim, patch_size, patch_size)
        self.norm = nn.LayerNorm(dim)
        self.grid = image_size // patch_size
        self.dim = dim

    def forward(self, images):
        x = self.patch_embed(images)              # (B, D, g, g)
        return self.norm(x.flatten(2).transpose(1, 2))


class PromptEncoder(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.point_proj = nn.Linear(2, dim)
        self.label_embed = nn.Embedding(2, dim)

    def forward(self, points, labels):
        return self.point_proj(points) + self.label_embed(labels.long())


class MaskDecoder(nn.Module):
    def __init__(self, dim: int = 16, num_patches: int = 16, num_heads: int = 2):
        super().__init__()
        self.mask_query = nn.Parameter(torch.zeros(1, 1, dim))
        self.img_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.prompt_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_patches)

    def forward(self, image_tokens, prompt_tokens):
        B = image_tokens.size(0)
        q = self.mask_query.expand(B, -1, -1)
        q, _ = self.img_attn(q, image_tokens, image_tokens, need_weights=False)
        q, _ = self.prompt_attn(q, prompt_tokens, prompt_tokens, need_weights=False)
        return self.head(self.norm(q)).squeeze(1)  # (B, num_patches)


class SAM(nn.Module):
    def __init__(self, image_size: int = 16, patch_size: int = 4, in_channels: int = 3,
                 dim: int = 16, proj_dim: int = 16):
        super().__init__()
        self.grid = image_size // patch_size
        self.num_patches = self.grid * self.grid
        self.image_encoder = PatchImageEncoder(image_size, patch_size, in_channels, dim)
        self.prompt_encoder = PromptEncoder(dim)
        self.image_proj = nn.Linear(dim, proj_dim)
        self.prompt_proj = nn.Linear(dim, proj_dim)
        self.mask_decoder = MaskDecoder(proj_dim, self.num_patches)

    def forward(self, images, points, labels):
        img_tokens = self.image_proj(self.image_encoder(images))
        prompt_tokens = self.prompt_proj(self.prompt_encoder(points, labels))
        mask_logits = self.mask_decoder(img_tokens, prompt_tokens)
        return mask_logits.view(-1, self.grid, self.grid)


def build_model(config: Config = None) -> SAM:
    if config is None:
        config = get_config("smoke")
    kw = config.model_kwargs
    return SAM(image_size=kw.get("image_size", 16), patch_size=kw.get("patch_size", 4),
               in_channels=kw.get("in_channels", 3), dim=kw.get("dim", 16),
               proj_dim=kw.get("proj_dim", 16))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    imgs = torch.randn(2, 3, 16, 16)
    pts = torch.rand(2, 3, 2) * 16
    labs = torch.tensor([[1, 0, 0], [1, 0, 0]])
    print("SAM masks:", m(imgs, pts, labs).shape)
