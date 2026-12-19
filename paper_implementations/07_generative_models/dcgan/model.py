"""DCGAN (Radford, Metz & Chintala 2016)."""
from __future__ import annotations
import torch
import torch.nn as nn

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


def _weights_init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.BatchNorm2d,)):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


class Generator(nn.Module):
    def __init__(self, latent_dim: int = 32, channels: int = 1, image_size: int = 32):
        super().__init__()
        base = image_size // 8  # 32 -> 4
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 64, base, 1, 0, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(True),
            nn.ConvTranspose2d(32, 16, 4, 2, 1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(True),
            nn.ConvTranspose2d(16, channels, 4, 2, 1, bias=False),
            nn.Tanh(),
        )
        self.latent_dim = latent_dim
        self.apply(_weights_init)

    def forward(self, z):
        if z.dim() == 2:
            z = z.view(z.size(0), self.latent_dim, 1, 1)
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, channels: int = 1, image_size: int = 32):
        super().__init__()
        k = image_size // 16 if image_size >= 32 else 2
        self.net = nn.Sequential(
            nn.Conv2d(channels, 16, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(16, 32, 4, 2, 1, bias=False), nn.BatchNorm2d(32), nn.LeakyReLU(0.2, True),
            nn.Conv2d(32, 64, 4, 2, 1, bias=False), nn.BatchNorm2d(64), nn.LeakyReLU(0.2, True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1),
        )
        self.apply(_weights_init)

    def forward(self, x):
        return self.net(x)


def build_model(config: Config = None) -> Generator:
    if config is None:
        config = get_config("smoke")
    return Generator(latent_dim=config.model_kwargs.get("latent_dim", 32),
                     channels=config.model_kwargs.get("channels", 1),
                     image_size=config.model_kwargs.get("image_size", 32))


if __name__ == "__main__":
    g = build_model(get_config("smoke"))
    d = Discriminator()
    z = torch.randn(2, 32)
    img = g(z)
    print("DCGAN sample:", img.shape, "disc score:", d(img).shape)
