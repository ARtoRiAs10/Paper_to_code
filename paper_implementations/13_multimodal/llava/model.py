"""LLaVA — vision encoder + projection + causal LLM (Liu et al. 2023)."""
from __future__ import annotations
import torch
import torch.nn as nn

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class VisionEncoder(nn.Module):
    def __init__(self, image_size: int = 32, patch_size: int = 8, in_channels: int = 3,
                 hidden: int = 16):
        super().__init__()
        self.patch_embed = nn.Conv2d(in_channels, hidden, patch_size, patch_size)
        self.norm = nn.LayerNorm(hidden)
        self.grid = image_size // patch_size
        self.num_patches = self.grid * self.grid
        self.hidden = hidden

    def forward(self, images):
        x = self.patch_embed(images)
        x = x.flatten(2).transpose(1, 2)
        return self.norm(x)


class Projector(nn.Module):
    """LLaVA linear projection from vision dim to LLM token dim."""
    def __init__(self, vision_dim: int, llm_dim: int):
        super().__init__()
        self.proj = nn.Linear(vision_dim, llm_dim)

    def forward(self, x):
        return self.proj(x)


class LLaVA(nn.Module):
    def __init__(self, image_size: int = 32, patch_size: int = 8, in_channels: int = 3,
                 vision_dim: int = 16, llm_dim: int = 32, vocab_size: int = 32,
                 num_heads: int = 2, num_layers: int = 1, max_len: int = 64):
        super().__init__()
        self.vision_encoder = VisionEncoder(image_size, patch_size, in_channels, vision_dim)
        self.projector = Projector(vision_dim, llm_dim)
        self.tok_embed = nn.Embedding(vocab_size, llm_dim)
        self.pos_embed = nn.Embedding(max_len, llm_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=llm_dim, nhead=num_heads, dim_feedforward=llm_dim * 4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.llm = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(llm_dim)
        self.lm_head = nn.Linear(llm_dim, vocab_size)
        self.max_len = max_len
        self.num_patches = self.vision_encoder.num_patches

    def forward(self, images, input_ids):
        img_tokens = self.projector(self.vision_encoder(images))  # (B, N, D)
        text_tokens = self.tok_embed(input_ids)                   # (B, T, D)
        x = torch.cat([img_tokens, text_tokens], dim=1)
        T = x.size(1)
        pos = torch.arange(T, device=x.device)
        x = x + self.pos_embed(pos).unsqueeze(0)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        x = self.llm(x, mask=causal)
        return self.lm_head(self.norm(x))

    def generate(self, images, prompt_ids, max_new_tokens: int = 5):
        ids = prompt_ids
        for _ in range(max_new_tokens):
            logits = self.forward(images, ids)
            nxt = logits[:, -1].argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
        return ids


def build_model(config: Config = None) -> LLaVA:
    if config is None:
        config = get_config("smoke")
    kw = config.model_kwargs
    return LLaVA(image_size=kw.get("image_size", 32), patch_size=kw.get("patch_size", 8),
                 in_channels=kw.get("in_channels", 3), vision_dim=kw.get("vision_dim", 16),
                 llm_dim=kw.get("llm_dim", 32), vocab_size=kw.get("vocab_size", 32),
                 num_heads=kw.get("num_heads", 2), num_layers=kw.get("num_layers", 1))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    imgs = torch.randn(2, 3, 32, 32)
    ids = torch.randint(0, 32, (2, 5))
    print("LLaVA logits:", m(imgs, ids).shape)
