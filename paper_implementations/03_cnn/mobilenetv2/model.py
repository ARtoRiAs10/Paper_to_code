"""
MobileNetV2: Inverted Residuals and Linear Bottlenecks — 2018

Reference: arXiv:1801.04381
Paper: "MobileNetV2: Inverted Residuals and Linear Bottlenecks"
Authors: Mark Sandler, Andrew Howard, Menglong Zhu, Andrey Zhmoginov, Liang-Chieh Chen
Venue: CVPR 2018
"""

from __future__ import annotations
import torch
import torch.nn as nn
from config import Config, get_config


def _make_divisible(v: int, divisor: int = 8, min_value: int = None) -> int:
    """Make channels divisible by 8 (for efficient computation)."""
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class ConvBNReLU(nn.Sequential):
    """Conv -> BN -> ReLU6."""

    def __init__(self, in_planes: int, out_planes: int, kernel_size: int = 3, stride: int = 1, groups: int = 1):
        padding = (kernel_size - 1) // 2
        super().__init__(
            nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_planes),
            nn.ReLU6(inplace=True),
        )


class InvertedResidual(nn.Module):
    """
    Inverted Residual Block (MobileNetV2).

    Paper section mapping:
    - Section 3.1: Inverted Residuals -> Expand (1x1) -> Depthwise (3x3) -> Project (1x1)
    - Section 3.2: Linear Bottlenecks -> No ReLU after projection
    - Section 3.3: Residual Connection -> Identity skip when stride=1 and in_channels=out_channels
    """

    def __init__(self, inp: int, oup: int, stride: int, expand_ratio: int):
        super().__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = self.stride == 1 and inp == oup

        layers = []
        if expand_ratio != 1:
            # Pointwise expansion
            layers.append(ConvBNReLU(inp, hidden_dim, kernel_size=1))

        # Depthwise convolution
        layers.extend([
            ConvBNReLU(hidden_dim, hidden_dim, stride=stride, groups=hidden_dim),
            # Pointwise projection (linear - no ReLU)
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        ])

        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class MobileNetV2(nn.Module):
    """
    MobileNetV2 implementation.

    Paper section mapping:
    - Section 3.1: Inverted Residuals with Linear Bottlenecks -> InvertedResidual class
    - Section 3.2: Network Architecture -> Table 1 (17 bottleneck layers)
    - Section 3.3: Implementation Details -> Depthwise separable convolutions, ReLU6

    Architecture (Table 1):
    - Input: 224x224
    - 1x 3x3 conv (32 channels)
    - 17 bottleneck layers (t=1,6)
    - 1x 1x1 conv (1280 channels)
    - Global average pool
    - Classifier
    """

    # Default architecture from paper Table 1
    # [t, c, n, s] where t=expand_ratio, c=output_channels, n=num_blocks, s=stride
    CFG = [
        [1, 16, 1, 1],
        [6, 24, 2, 2],
        [6, 32, 3, 2],
        [6, 64, 4, 2],
        [6, 96, 3, 1],
        [6, 160, 3, 2],
        [6, 320, 1, 1],
    ]

    def __init__(self, config: Config):
        super().__init__()
        self.config = config

        num_classes = config.model_kwargs.get("num_classes", 1000)
        width_mult = config.model_kwargs.get("width_mult", 1.0)
        round_nearest = config.model_kwargs.get("round_nearest", 8)
        dropout = config.model_kwargs.get("dropout", 0.2)

        input_channel = _make_divisible(32 * width_mult, round_nearest)
        last_channel = _make_divisible(1280 * max(1.0, width_mult), round_nearest)

        # ---- First layer ----
        features = [ConvBNReLU(3, input_channel, stride=2)]

        # ---- Inverted residual blocks ----
        for t, c, n, s in self.CFG:
            output_channel = _make_divisible(c * width_mult, round_nearest)
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(InvertedResidual(input_channel, output_channel, stride, t))
                input_channel = output_channel

        # ---- Last layer ----
        features.append(ConvBNReLU(input_channel, last_channel, kernel_size=1))

        self.features = nn.Sequential(*features)

        # ---- Classifier ----
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(last_channel, num_classes),
        )

        # Weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def get_num_params(self, non_embedding: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @classmethod
    def from_pretrained(cls, checkpoint_path: str, config: Config = None, strict: bool = True) -> "MobileNetV2":
        if config is None:
            config = get_config("smoke")
        model = cls(config)
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=strict)
        return model


# Convenience factory functions
def MobileNetV2_100(config: Config = None, **kwargs) -> MobileNetV2:
    """MobileNetV2 1.0x (standard)"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"width_mult": 1.0, **kwargs})
    return MobileNetV2(config)


def MobileNetV2_075(config: Config = None, **kwargs) -> MobileNetV2:
    """MobileNetV2 0.75x"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"width_mult": 0.75, **kwargs})
    return MobileNetV2(config)


def MobileNetV2_050(config: Config = None, **kwargs) -> MobileNetV2:
    """MobileNetV2 0.5x"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"width_mult": 0.5, **kwargs})
    return MobileNetV2(config)


def MobileNetV2_140(config: Config = None, **kwargs) -> MobileNetV2:
    """MobileNetV2 1.4x"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"width_mult": 1.4, **kwargs})
    return MobileNetV2(config)


def build_model(config: Config = None) -> MobileNetV2:
    """Factory function."""
    if config is None:
        config = get_config("smoke")
    return MobileNetV2(config)


# ============================================================
# Example usage / smoke test
# ============================================================

if __name__ == "__main__":
    cfg = get_config("smoke")
    model = build_model(cfg)
    print(f"Model: MobileNetV2")
    print(f"Params: {model.get_num_params():,}")

    x = torch.randn(cfg.batch_size, 3, 32, 32)
    with torch.no_grad():
        y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print("✅ Smoke forward pass OK")