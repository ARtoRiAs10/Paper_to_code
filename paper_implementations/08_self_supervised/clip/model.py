"""CLIP: contrastive image-text pretraining (Radford et al. 2021)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class ImageEncoder(nn.Module):
    def __init__(self, image_dim: int = 3 * 16 * 16, embed_dim: int = 32, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(image_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, embed_dim),
        )

    def forward(self, images):
        return self.net(images.reshape(images.size(0), -1))


class TextEncoder(nn.Module):
    def __init__(self, vocab_size: int = 64, embed_dim: int = 32, dim: int = 32):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim)
        self.proj = nn.Linear(dim, embed_dim)

    def forward(self, tokens):
        h = self.emb(tokens).mean(dim=1)
        return self.proj(h)


class CLIP(nn.Module):
    def __init__(self, image_dim: int = 3 * 16 * 16, vocab_size: int = 64,
                 embed_dim: int = 32, image_hidden: int = 64, text_dim: int = 32):
        super().__init__()
        self.image_encoder = ImageEncoder(image_dim, embed_dim, image_hidden)
        self.text_encoder = TextEncoder(vocab_size, embed_dim, text_dim)
        self.logit_scale = nn.Parameter(torch.tensor(2.6592))  # log(1/0.07)

    def encode_image(self, images):
        return F.normalize(self.image_encoder(images), dim=-1)

    def encode_text(self, tokens):
        return F.normalize(self.text_encoder(tokens), dim=-1)

    def forward(self, images, tokens):
        img = self.encode_image(images)
        txt = self.encode_text(tokens)
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits_per_image = scale * img @ txt.t()
        logits_per_text = logits_per_image.t()
        return logits_per_image, logits_per_text

    def contrastive_loss(self, images, tokens):
        logits_per_image, logits_per_text = self(images, tokens)
        B = images.size(0)
        labels = torch.arange(B, device=images.device)
        loss = (F.cross_entropy(logits_per_image, labels) +
                F.cross_entropy(logits_per_text, labels)) / 2.0
        return loss, logits_per_image

    def zero_shot_classify(self, images, class_tokens):
        """class_tokens: (C, T) -> predicted class indices (B,)."""
        logits_per_image, _ = self(images, class_tokens)
        return logits_per_image.argmax(dim=-1)


def build_model(config: Config = None) -> CLIP:
    if config is None:
        config = get_config("smoke")
    return CLIP(image_dim=config.model_kwargs.get("image_dim", 3 * 16 * 16),
                vocab_size=config.model_kwargs.get("vocab_size", 64),
                embed_dim=config.model_kwargs.get("embed_dim", 32))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    images = torch.randn(4, 3, 16, 16)
    tokens = torch.randint(0, 64, (4, 5))
    loss, logits = m.contrastive_loss(images, tokens)
    print("CLIP loss:", float(loss), "logits:", tuple(logits.shape))
