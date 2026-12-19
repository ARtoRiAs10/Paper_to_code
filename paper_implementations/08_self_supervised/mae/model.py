"""Masked Autoencoder (He et al. 2022)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


def patchify(imgs: torch.Tensor, p: int) -> torch.Tensor:
    B, C, H, W = imgs.shape
    x = imgs.unfold(2, p, p).unfold(3, p, p)         # (B,C,H/p,W/p,p,p)
    x = x.permute(0, 2, 3, 1, 4, 5).contiguous()
    return x.view(B, (H // p) * (W // p), p * p * C)


def unpatchify(patches: torch.Tensor, p: int, C: int, H: int, W: int) -> torch.Tensor:
    B = patches.size(0)
    x = patches.view(B, H // p, W // p, C, p, p)
    x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
    return x.view(B, C, H, W)


class MAE(nn.Module):
    def __init__(self, image_size: int = 32, patch_size: int = 8, in_channels: int = 3,
                 dim: int = 16, depth: int = 1, num_heads: int = 2, decoder_dim: int = 32):
        super().__init__()
        assert image_size % patch_size == 0
        self.image_size = image_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.dim = dim
        n_patches = (image_size // patch_size) ** 2
        self.n_patches = n_patches
        self.patch_dim = patch_size * patch_size * in_channels
        self.patch_embed = nn.Linear(self.patch_dim, dim)
        self.enc_pos = nn.Parameter(torch.zeros(1, n_patches, dim))
        nn.init.trunc_normal_(self.enc_pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=num_heads,
                                           dim_feedforward=dim * 4,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.enc_norm = nn.LayerNorm(dim)
        self.decoder_embed = nn.Linear(dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.dec_pos = nn.Parameter(torch.zeros(1, n_patches, decoder_dim))
        nn.init.trunc_normal_(self.dec_pos, std=0.02)
        self.decoder = nn.Sequential(
            nn.LayerNorm(decoder_dim), nn.Linear(decoder_dim, decoder_dim), nn.GELU(),
            nn.Linear(decoder_dim, self.patch_dim),
        )
        self.decoder_dim = decoder_dim

    def forward(self, imgs, mask_ratio: float = 0.75):
        B, C, H, W = imgs.shape
        patches = patchify(imgs, self.patch_size)       # (B, N, patch_dim)
        N = patches.size(1)
        len_keep = int(N * (1 - mask_ratio))
        noise = torch.rand(B, N, device=imgs.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]
        # visible tokens
        x_vis = torch.gather(patches, 1, ids_keep.unsqueeze(-1).expand(-1, -1, self.patch_dim))
        x_vis = self.patch_embed(x_vis) + torch.gather(self.enc_pos.expand(B, -1, -1), 1,
                                                        ids_keep.unsqueeze(-1).expand(-1, -1, self.dim))
        enc = self.enc_norm(self.encoder(x_vis))
        enc = self.decoder_embed(enc)
        # append mask tokens and unshuffle
        mask_tokens = self.mask_token.expand(B, N - len_keep, -1)
        x_all = torch.cat([enc, mask_tokens], dim=1)
        x_all = torch.gather(x_all, 1, ids_restore.unsqueeze(-1).expand(-1, -1, self.decoder_dim))
        x_all = x_all + self.dec_pos
        pred = self.decoder(x_all)  # (B, N, patch_dim)
        # reconstruction loss on masked patches only
        mask = torch.zeros(B, N, device=imgs.device)
        mask[:, len_keep:] = 1.0
        target = patches
        loss_per_patch = ((pred - target) ** 2).mean(dim=-1)
        loss = (loss_per_patch * mask).sum() / mask.sum().clamp(min=1.0)
        return loss, pred, mask

    def reconstruct(self, imgs, mask_ratio: float = 0.75):
        loss, pred, mask = self.forward(imgs, mask_ratio)
        recon = unpatchify(pred, self.patch_size, self.in_channels,
                           self.image_size, self.image_size)
        return recon, mask


def build_model(config: Config = None) -> MAE:
    if config is None:
        config = get_config("smoke")
    return MAE(image_size=config.model_kwargs.get("image_size", 32),
               patch_size=config.model_kwargs.get("patch_size", 8),
               in_channels=config.model_kwargs.get("in_channels", 3),
               dim=config.model_kwargs.get("dim", 16),
               depth=config.model_kwargs.get("depth", 1),
               num_heads=config.model_kwargs.get("num_heads", 2),
               decoder_dim=config.model_kwargs.get("decoder_dim", 32))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    x = torch.randn(12, 3, 32, 32)
    loss, pred, mask = m(x)
    print("MAE loss:", float(loss), "masked frac:", float(mask.mean()))
