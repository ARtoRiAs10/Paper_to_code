"""WaveNet (van den Oord et al. 2016) — dilated gated causal convolutions."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class CausalConv1d(nn.Module):
    """1D convolution with left padding so output t only depends on inputs <= t."""
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 2, dilation: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)

    def forward(self, x):
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class WaveNetBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 2, dilation: int = 1):
        super().__init__()
        self.conv = CausalConv1d(dim, 2 * dim, kernel_size, dilation)
        self.residual = nn.Conv1d(dim, dim, 1)
        self.skip = nn.Conv1d(dim, dim, 1)

    def forward(self, x):
        h = self.conv(x)
        filt, gate = h.chunk(2, dim=1)
        h = torch.tanh(filt) * torch.sigmoid(gate)
        res = self.residual(h)
        skip = self.skip(h)
        return x + res, skip


class WaveNet(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 1, dim: int = 16,
                 kernel_size: int = 2, dilations=(1, 2, 4, 8, 1, 2, 4, 8)):
        super().__init__()
        self.input_conv = nn.Conv1d(in_channels, dim, 1)
        self.blocks = nn.ModuleList([WaveNetBlock(dim, kernel_size, d) for d in dilations])
        self.out1 = nn.ReLU()
        self.out2 = nn.Conv1d(dim, dim, 1)
        self.out3 = nn.ReLU()
        self.out4 = nn.Conv1d(dim, out_channels, 1)
        self.receptive_field = 1 + sum((kernel_size - 1) * d for d in dilations)

    def forward(self, x):
        h = self.input_conv(x)
        skip_sum = 0
        for blk in self.blocks:
            h, skip = blk(h)
            skip_sum = skip_sum + skip
        out = self.out4(self.out3(self.out2(self.out1(skip_sum))))
        return out


def build_model(config: Config = None) -> WaveNet:
    if config is None:
        config = get_config("smoke")
    kw = config.model_kwargs
    return WaveNet(in_channels=kw.get("in_channels", 1), out_channels=kw.get("out_channels", 1),
                   dim=kw.get("dim", 16), kernel_size=kw.get("kernel_size", 2),
                   dilations=kw.get("dilations", (1, 2, 4, 8, 1, 2, 4, 8)))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    x = torch.randn(2, 1, 32)
    print("WaveNet out:", m(x).shape, "receptive field:", m.receptive_field)
