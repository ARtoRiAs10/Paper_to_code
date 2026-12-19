"""VQ-VAE (van den Oord et al. 2017)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class VectorQuantizer(nn.Module):
    """Nearest-neighbour codebook lookup with straight-through estimator."""
    def __init__(self, num_embeddings: int = 16, embedding_dim: int = 8, commitment: float = 0.25):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment = commitment
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1.0 / num_embeddings, 1.0 / num_embeddings)

    def forward(self, z):
        # z: (B, D) -> quantized, indices (B,), vq_loss
        dist = (z.pow(2).sum(1, keepdim=True)
                - 2 * z @ self.embedding.weight.t()
                + self.embedding.weight.pow(2).sum(1))
        indices = dist.argmin(dim=-1)
        quantized = self.embedding(indices)
        codebook_loss = F.mse_loss(quantized, z.detach())
        commit_loss = F.mse_loss(z, quantized.detach())
        vq_loss = codebook_loss + self.commitment * commit_loss
        # straight-through: gradients flow to encoder through quantized
        quantized_st = z + (quantized - z).detach()
        return quantized_st, indices, vq_loss


class VQVAE(nn.Module):
    def __init__(self, input_dim: int = 64, hidden_dim: int = 64,
                 embedding_dim: int = 8, num_embeddings: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                                     nn.Linear(hidden_dim, embedding_dim))
        self.quantizer = VectorQuantizer(num_embeddings, embedding_dim)
        self.decoder = nn.Sequential(nn.Linear(embedding_dim, hidden_dim), nn.ReLU(),
                                     nn.Linear(hidden_dim, input_dim), nn.Sigmoid())

    def forward(self, x):
        shape = x.shape
        flat = x.reshape(shape[0], -1)
        z = self.encoder(flat)
        quantized, indices, vq_loss = self.quantizer(z)
        recon_flat = self.decoder(quantized)
        recon = recon_flat.reshape(shape)
        recon_loss = F.binary_cross_entropy(recon_flat.clamp(1e-6, 1 - 1e-6), flat.clamp(0, 1), reduction="sum") / shape[0]
        return recon, recon_loss + vq_loss, {"recon": recon_loss.item(), "vq": vq_loss.item()}, indices

    def encode(self, x):
        return self.quantizer(self.encoder(x.reshape(x.size(0), -1)))[1]


def build_model(config: Config = None) -> VQVAE:
    if config is None:
        config = get_config("smoke")
    return VQVAE(input_dim=config.model_kwargs.get("input_dim", 64),
                 hidden_dim=config.model_kwargs.get("hidden_dim", 64),
                 embedding_dim=config.model_kwargs.get("embedding_dim", 8),
                 num_embeddings=config.model_kwargs.get("num_embeddings", 16))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    x = torch.rand(4, 1, 8, 8)
    recon, loss, stats, idx = m(x)
    print("VQ-VAE:", recon.shape, float(loss), stats)
