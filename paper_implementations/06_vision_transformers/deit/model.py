"""DeiT: Distillation through attention (Touvron et al. 2021)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class DeiT(nn.Module):
    def __init__(self, image_size: int = 32, patch_size: int = 8, in_channels: int = 3,
                 num_classes: int = 10, embed_dim: int = 64, depth: int = 2,
                 num_heads: int = 4, mlp_dim: int = 128):
        super().__init__()
        self.patch_embed = nn.Conv2d(in_channels, embed_dim, patch_size, patch_size)
        n_patches = (image_size // patch_size) ** 2
        self.n_patches = n_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 2, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.dist_token, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=mlp_dim,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        self.dist_head = nn.Linear(embed_dim, num_classes)

    def forward_tokens(self, images):
        B = images.size(0)
        patches = self.patch_embed(images).flatten(2).transpose(1, 2)
        tokens = torch.cat([self.cls_token.expand(B, -1, -1),
                            self.dist_token.expand(B, -1, -1), patches], dim=1)
        tokens = tokens + self.pos_embed[:, :tokens.size(1), :]
        tokens = self.norm(self.encoder(tokens))
        return tokens[:, 0], tokens[:, 1]

    def forward(self, images, return_tokens: bool = False):
        cls_tok, dist_tok = self.forward_tokens(images)
        cls_logits = self.head(cls_tok)
        dist_logits = self.dist_head(dist_tok)
        if return_tokens:
            return cls_logits, dist_logits
        return (cls_logits + dist_logits) / 2


def deit_loss(cls_logits, dist_logits, labels, alpha: float = 0.5,
              teacher_logits=None, temperature: float = 3.0):
    """Hard-label distillation (paper Eq. 2) with optional soft teacher KL."""
    hard = 0.5 * (F.cross_entropy(cls_logits, labels) + F.cross_entropy(dist_logits, labels))
    if teacher_logits is None:
        return hard
    soft = F.kl_div(F.log_softmax(cls_logits / temperature, dim=-1),
                    F.softmax(teacher_logits / temperature, dim=-1),
                    reduction="batchmean") * (temperature ** 2)
    return alpha * hard + (1 - alpha) * soft


def build_model(config: Config = None) -> DeiT:
    if config is None:
        config = get_config("smoke")
    kw = config.model_kwargs
    return DeiT(image_size=kw.get("image_size", 32), patch_size=kw.get("patch_size", 8),
                num_classes=kw.get("num_classes", 10), embed_dim=kw.get("embed_dim", 64),
                depth=kw.get("depth", 2), num_heads=kw.get("num_heads", 4),
                mlp_dim=kw.get("mlp_dim", 128))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    print("DeiT:", m(torch.randn(2, 3, 32, 32)).shape)
