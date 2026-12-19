"""Quantization-Aware Training with fake-quant + straight-through estimator."""
from __future__ import annotations
import torch
import torch.nn as nn

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


def fake_quantize(x: torch.Tensor, bits: int = 4, per_tensor: bool = True) -> torch.Tensor:
    """Symmetric fake quantization with straight-through gradient.

    q = clamp(round(x / s), -qmax, qmax) * s,  s = max|x| / qmax
    """
    qmax = (2 ** (bits - 1)) - 1
    if per_tensor:
        scale = x.detach().abs().max().clamp(min=1e-8) / qmax
    else:
        scale = x.detach().abs().amax(dim=0, keepdim=True).clamp(min=1e-8) / qmax
    q = torch.clamp(torch.round(x / scale), -qmax, qmax) * scale
    return x + (q - x).detach()  # straight-through


class QATLinear(nn.Module):
    """Linear layer with fake-quantised weight and activation."""
    def __init__(self, in_features: int, out_features: int, bits: int = 4,
                 quantize_activation: bool = True, bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.bits = bits
        self.quantize_activation = quantize_activation

    def forward(self, x):
        w = fake_quantize(self.linear.weight, self.bits)
        if self.quantize_activation:
            x = fake_quantize(x, self.bits)
        return nn.functional.linear(x, w, self.linear.bias)


class QATMLP(nn.Module):
    def __init__(self, input_dim: int = 8, hidden: int = 32, num_classes: int = 4, bits: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            QATLinear(input_dim, hidden, bits), nn.ReLU(),
            QATLinear(hidden, num_classes, bits),
        )

    def forward(self, x):
        return self.net(x)


def build_model(config: Config = None) -> QATMLP:
    if config is None:
        config = get_config("smoke")
    return QATMLP(input_dim=config.model_kwargs.get("input_dim", 8),
                  hidden=config.model_kwargs.get("hidden", 32),
                  num_classes=config.model_kwargs.get("num_classes", 4),
                  bits=config.bits)


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    print("QAT out:", m(torch.randn(2, 8)).shape)
