"""
U-Net: Convolutional Networks for Biomedical Image Segmentation — 2015

Reference: arXiv:1505.04597
Paper: "U-Net: Convolutional Networks for Biomedical Image Segmentation"
Authors: Olaf Ronneberger, Philipp Fischer, Thomas Brox
Venue: MICCAI 2015
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config, get_config


class DoubleConv(nn.Module):
    """(Convolution -> BN -> ReLU) * 2"""

    def __init__(self, in_channels: int, out_channels: int, mid_channels: int = None):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv."""

    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = True):
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        # Input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net implementation.

    Paper section mapping:
    - Section 2: Architecture -> Contracting path (encoder) + Expanding path (decoder)
    - Figure 1: U-shaped architecture with skip connections
    - Section 3: Training -> Data augmentation, weighted loss

    Architecture:
    - Encoder (contracting path): 4 downsampling steps
    - Bottleneck: 2 conv layers at lowest resolution
    - Decoder (expanding path): 4 upsampling steps with skip connections
    - Final 1x1 conv for class prediction
    """

    def __init__(self, config: Config):
        super().__init__()
        self.config = config

        n_channels = config.model_kwargs.get("in_channels", 3)
        n_classes = config.model_kwargs.get("num_classes", 10)
        bilinear = config.model_kwargs.get("bilinear", True)
        base_channels = config.model_kwargs.get("base_channels", 64)

        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        # ---- Encoder (Contracting Path) ----
        self.inc = DoubleConv(n_channels, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        factor = 2 if bilinear else 1
        self.down4 = Down(base_channels * 8, base_channels * 16 // factor)

        # ---- Decoder (Expanding Path) ----
        self.up1 = Up(base_channels * 16, base_channels * 8 // factor, bilinear)
        self.up2 = Up(base_channels * 8, base_channels * 4 // factor, bilinear)
        self.up3 = Up(base_channels * 4, base_channels * 2 // factor, bilinear)
        self.up4 = Up(base_channels * 2, base_channels, bilinear)

        # ---- Final 1x1 Conv ----
        self.outc = OutConv(base_channels, n_classes)

        # Weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Decoder with skip connections
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        # Output
        logits = self.outc(x)
        return logits

    def get_num_params(self, non_embedding: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @classmethod
    def from_pretrained(cls, checkpoint_path: str, config: Config = None, strict: bool = True) -> "UNet":
        if config is None:
            config = get_config("smoke")
        model = cls(config)
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=strict)
        return model


# Convenience factory functions
def UNet_vanilla(config: Config = None, **kwargs) -> UNet:
    """Standard U-Net"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"bilinear": True, **kwargs})
    return UNet(config)


def UNet_transpose(config: Config = None, **kwargs) -> UNet:
    """U-Net with transposed convolutions for upsampling"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"bilinear": False, **kwargs})
    return UNet(config)


def build_model(config: Config = None) -> UNet:
    """Factory function."""
    if config is None:
        config = get_config("smoke")
    return UNet(config)


# ============================================================
# Example usage / smoke test
# ============================================================

if __name__ == "__main__":
    cfg = get_config("smoke")
    model = build_model(cfg)
    print(f"Model: U-Net")
    print(f"Params: {model.get_num_params():,}")

    x = torch.randn(cfg.batch_size, 3, 32, 32)
    with torch.no_grad():
        y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print("✅ Smoke forward pass OK")