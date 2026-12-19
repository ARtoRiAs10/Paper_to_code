"""WGAN-GP (Gulrajani et al. 2017)."""
from __future__ import annotations
import torch
import torch.nn as nn

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class Generator(nn.Module):
    def __init__(self, latent_dim: int = 32, channels: int = 1, image_size: int = 32):
        super().__init__()
        base = image_size // 8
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

    def forward(self, z):
        if z.dim() == 2:
            z = z.view(z.size(0), self.latent_dim, 1, 1)
        return self.net(z)


class Critic(nn.Module):
    """No sigmoid; outputs an unconstrained scalar score."""
    def __init__(self, channels: int = 1, image_size: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, 16, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(16, 32, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)


def gradient_penalty(critic: nn.Module, real: torch.Tensor, fake: torch.Tensor,
                     lambda_gp: float = 10.0) -> torch.Tensor:
    """GP = lambda * E[(||∇_{x_hat} D(x_hat)||_2 - 1)^2], x_hat = α·real + (1-α)·fake."""
    B = real.size(0)
    alpha = torch.rand(B, *([1] * (real.dim() - 1)), device=real.device, dtype=real.dtype)
    x_hat = (alpha * real + (1 - alpha) * fake).detach().requires_grad_(True)
    score = critic(x_hat)
    grads = torch.autograd.grad(outputs=score.sum(), inputs=x_hat, create_graph=True)[0]
    grads = grads.reshape(B, -1)
    grad_norm = grads.norm(2, dim=1)
    return lambda_gp * ((grad_norm - 1.0) ** 2).mean()


def critic_loss(critic, real, fake, lambda_gp=10.0):
    """WGAN critic loss to minimise: E[D(fake)] - E[D(real)] + GP."""
    return critic(fake).mean() - critic(real).mean() + gradient_penalty(critic, real, fake, lambda_gp)


def generator_loss(critic, fake):
    """WGAN generator loss to minimise: -E[D(fake)]."""
    return -critic(fake).mean()


def build_model(config: Config = None) -> Generator:
    if config is None:
        config = get_config("smoke")
    return Generator(latent_dim=config.model_kwargs.get("latent_dim", 32),
                     channels=config.model_kwargs.get("channels", 1),
                     image_size=config.model_kwargs.get("image_size", 32))


if __name__ == "__main__":
    g = build_model(get_config("smoke"))
    c = Critic()
    z = torch.randn(2, 32)
    fake = g(z); real = torch.randn(2, 1, 32, 32)
    print("WGAN-GP critic loss:", float(critic_loss(c, real, fake)))
