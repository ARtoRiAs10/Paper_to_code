"""Xavier/Glorot and He/Kaiming initialization from scratch."""
from __future__ import annotations
import math
import torch
import torch.nn as nn

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


def calculate_gain(nonlinearity: str, param: float = None) -> float:
    if nonlinearity == "tanh":
        return 5.0 / 3.0
    if nonlinearity == "relu":
        return math.sqrt(2.0)
    if nonlinearity in ("leaky_relu",):
        a = param if param is not None else 0.01
        return math.sqrt(2.0 / (1 + a ** 2))
    return 1.0


def _fan_in_out(tensor: torch.Tensor):
    if tensor.dim() < 2:
        raise ValueError("Fan requires at least 2D tensor")
    receptive = tensor[0][0].numel() if tensor.dim() > 2 else 1
    fan_in = tensor.size(1) * receptive
    fan_out = tensor.size(0) * receptive
    return fan_in, fan_out


def xavier_uniform_(tensor, gain: float = 1.0):
    fan_in, fan_out = _fan_in_out(tensor)
    std = gain * math.sqrt(2.0 / (fan_in + fan_out))
    bound = math.sqrt(3.0) * std
    with torch.no_grad():
        tensor.uniform_(-bound, bound)
    return tensor


def xavier_normal_(tensor, gain: float = 1.0):
    fan_in, fan_out = _fan_in_out(tensor)
    std = gain * math.sqrt(2.0 / (fan_in + fan_out))
    with torch.no_grad():
        tensor.normal_(0.0, std)
    return tensor


def kaiming_uniform_(tensor, a: float = 0.0, mode: str = "fan_in",
                     nonlinearity: str = "relu"):
    fan_in, fan_out = _fan_in_out(tensor)
    fan = fan_in if mode == "fan_in" else fan_out
    gain = calculate_gain(nonlinearity, a)
    std = gain / math.sqrt(fan)
    bound = math.sqrt(3.0) * std
    with torch.no_grad():
        tensor.uniform_(-bound, bound)
    return tensor


def kaiming_normal_(tensor, a: float = 0.0, mode: str = "fan_in",
                    nonlinearity: str = "relu"):
    fan_in, fan_out = _fan_in_out(tensor)
    fan = fan_in if mode == "fan_in" else fan_out
    gain = calculate_gain(nonlinearity, a)
    std = gain / math.sqrt(fan)
    with torch.no_grad():
        tensor.normal_(0.0, std)
    return tensor


def init_model(model: nn.Module, scheme: str = "he") -> nn.Module:
    for m in model.modules():
        if isinstance(m, nn.Linear):
            if scheme == "xavier":
                xavier_uniform_(m.weight, calculate_gain("tanh"))
            elif scheme == "he":
                kaiming_normal_(m.weight, nonlinearity="relu")
            elif scheme == "kaiming_uniform":
                kaiming_uniform_(m.weight, nonlinearity="relu")
            else:
                raise ValueError(f"unknown scheme {scheme}")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    return model


class TinyInitNet(nn.Module):
    def __init__(self, in_dim: int = 32, hidden: int = 64, out_dim: int = 10, scheme: str = "he"):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
        init_model(self, scheme=scheme)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def build_model(config: Config = None) -> TinyInitNet:
    if config is None:
        config = get_config("smoke")
    return TinyInitNet(config.model_kwargs.get("in_dim", 32),
                       config.model_kwargs.get("hidden", 64),
                       config.model_kwargs.get("out_dim", 10),
                       scheme=config.model_kwargs.get("scheme", "he"))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    print("out:", m(torch.randn(4, 32)).shape)
