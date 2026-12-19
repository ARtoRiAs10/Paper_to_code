"""PatchTST (Nie et al. 2023): patched, channel-independent transformer forecaster."""
from __future__ import annotations
import torch
import torch.nn as nn

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class PatchTST(nn.Module):
    def __init__(self, seq_len: int = 32, patch_len: int = 8, stride: int = 8,
                 d_model: int = 16, n_heads: int = 2, n_layers: int = 1,
                 horizon: int = 8, dropout: float = 0.0):
        super().__init__()
        assert seq_len >= patch_len
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.stride = stride
        self.horizon = horizon
        self.num_patches = (seq_len - patch_len) // stride + 1
        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(self.num_patches * d_model, horizon)

    def forward(self, x):
        """x: (B, seq_len, C) -> (B, horizon, C) (channel-independent)."""
        B, L, C = x.shape
        # channel independence: treat each channel as an independent series
        h = x.permute(0, 2, 1).reshape(B * C, L)          # (B*C, L)
        patches = h.unfold(dimension=1, size=self.patch_len, step=self.stride)  # (B*C, P, patch_len)
        tokens = self.patch_embed(patches) + self.pos_embed[:, :patches.size(1), :]
        tokens = self.encoder(tokens)
        tokens = self.norm(tokens).reshape(B * C, -1)
        out = self.head(tokens).reshape(B, C, self.horizon)
        return out.permute(0, 2, 1)                        # (B, horizon, C)

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())


def build_model(config: Config = None) -> PatchTST:
    if config is None:
        config = get_config("smoke")
    kw = config.model_kwargs
    return PatchTST(seq_len=kw.get("seq_len", 32), patch_len=kw.get("patch_len", 8),
                    stride=kw.get("stride", 8), d_model=kw.get("d_model", 16),
                    n_heads=kw.get("n_heads", 2), n_layers=kw.get("n_layers", 1),
                    horizon=kw.get("horizon", 8))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    x = torch.randn(4, 32, 1)
    print("PatchTST:", m(x).shape, "patches:", m.num_patches)
