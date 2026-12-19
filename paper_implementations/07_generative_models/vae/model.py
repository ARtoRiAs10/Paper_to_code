"""Variational Autoencoder (Kingma & Welling 2013)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class VAE(nn.Module):
    """MLP VAE over flattened images (e.g. 28x28)."""
    def __init__(self, input_dim: int = 784, hidden_dim: int = 128, latent_dim: int = 16):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, input_dim), nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.encoder(x.reshape(x.size(0), -1))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z).reshape(x.shape)
        return recon, mu, logvar

    def loss(self, x, beta: float = 1.0):
        recon, mu, logvar = self(x)
        recon_loss = F.binary_cross_entropy(recon.clamp(1e-6, 1 - 1e-6),
                                            x.reshape(x.shape).clamp(0, 1),
                                            reduction="sum") / x.size(0)
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
        loss = recon_loss + beta * kl
        return loss, {"recon": recon_loss.item(), "kl": kl.item()}

    @torch.no_grad()
    def sample(self, n: int, device=None):
        z = torch.randn(n, self.latent_dim, device=device or next(self.parameters()).device)
        return self.decode(z).reshape(n, 1, 28, 28)

    @torch.no_grad()
    def reconstruct(self, x):
        mu, _ = self.encode(x)
        return self.decode(mu).reshape(x.shape)


def build_model(config: Config = None) -> VAE:
    if config is None:
        config = get_config("smoke")
    return VAE(input_dim=config.model_kwargs.get("input_dim", 784),
               hidden_dim=config.model_kwargs.get("hidden_dim", 128),
               latent_dim=config.model_kwargs.get("latent_dim", 16))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    x = torch.rand(4, 1, 28, 28)
    loss, stats = m.loss(x)
    print("VAE loss:", float(loss), stats)
