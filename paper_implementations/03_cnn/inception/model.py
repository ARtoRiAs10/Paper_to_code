"""
Going Deeper with Convolutions — 2014

Reference: arXiv:1409.4842
Paper: "Going Deeper with Convolutions"
Authors: Christian Szegedy, Wei Liu, Yangqing Jia, Pierre Sermanet, Scott Reed,
         Dragomir Anguelov, Dumitru Erhan, Vincent Vanhoucke, Andrew Rabinovich
Venue: CVPR 2015 (GoogleNet/Inception v1)
"""

from __future__ import annotations
import torch
import torch.nn as nn
from config import Config, get_config


class BasicConv2d(nn.Module):
    """Basic convolution with BatchNorm and ReLU."""

    def __init__(self, in_channels: int, out_channels: int, **kwargs):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, bias=False, **kwargs)
        self.bn = nn.BatchNorm2d(out_channels, eps=0.001)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class Inception(nn.Module):
    """
    Inception module (Figure 5 in paper).

    Performs parallel convolutions at multiple scales:
    - 1x1 conv
    - 1x1 conv -> 3x3 conv
    - 1x1 conv -> 5x5 conv
    - 3x3 maxpool -> 1x1 conv
    """

    def __init__(
        self,
        in_channels: int,
        ch1x1: int,
        ch3x3red: int,
        ch3x3: int,
        ch5x5red: int,
        ch5x5: int,
        pool_proj: int,
    ):
        super().__init__()

        # Branch 1: 1x1 conv
        self.branch1 = BasicConv2d(in_channels, ch1x1, kernel_size=1)

        # Branch 2: 1x1 -> 3x3
        self.branch2 = nn.Sequential(
            BasicConv2d(in_channels, ch3x3red, kernel_size=1),
            BasicConv2d(ch3x3red, ch3x3, kernel_size=3, padding=1),
        )

        # Branch 3: 1x1 -> 5x5
        self.branch3 = nn.Sequential(
            BasicConv2d(in_channels, ch5x5red, kernel_size=1),
            BasicConv2d(ch5x5red, ch5x5, kernel_size=5, padding=2),
        )

        # Branch 4: 3x3 maxpool -> 1x1
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1, ceil_mode=True),
            BasicConv2d(in_channels, pool_proj, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)
        branch4 = self.branch4(x)

        # Concatenate along channel dimension
        outputs = [branch1, branch2, branch3, branch4]
        return torch.cat(outputs, 1)


class InceptionAux(nn.Module):
    """Auxiliary classifier (used in GoogLeNet for deeper supervision)."""

    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))
        self.conv = BasicConv2d(in_channels, 128, kernel_size=1)
        self.fc1 = nn.Linear(128 * 4 * 4, 1024)
        self.fc2 = nn.Linear(1024, num_classes)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.avgpool(x)
        x = self.conv(x)
        x = torch.flatten(x, 1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class GoogLeNet(nn.Module):
    """
    GoogLeNet / Inception v1 implementation.

    Paper section mapping:
    - Section 2: Inception Architecture -> Inception module class
    - Section 3: GoogLeNet Architecture -> GoogLeNet class (Table 1)
    - Section 4.2: Auxiliary Classifiers -> InceptionAux class
    - Section 4.3: Training Details -> Weight initialization

    Architecture (Table 1):
    - 22 layers with parameters (27 including pooling)
    - 9 Inception modules
    - 2 auxiliary classifiers (used only during training)
    """

    def __init__(self, config: Config):
        super().__init__()
        self.config = config

        num_classes = config.model_kwargs.get("num_classes", 1000)
        aux_logits = config.model_kwargs.get("aux_logits", True)
        dropout = config.model_kwargs.get("dropout", 0.4)
        init_weights = config.model_kwargs.get("init_weights", True)

        self.aux_logits = aux_logits

        # ---- Stem (pre-Inception layers) ----
        # Paper Table 1: 7x7 conv, 64, stride 2 -> 3x3 maxpool -> 1x1 conv -> 3x3 conv -> 3x3 maxpool
        self.conv1 = BasicConv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.maxpool1 = nn.MaxPool2d(3, stride=2, ceil_mode=True)
        self.conv2 = BasicConv2d(64, 64, kernel_size=1)
        self.conv3 = BasicConv2d(64, 192, kernel_size=3, padding=1)
        self.maxpool2 = nn.MaxPool2d(3, stride=2, ceil_mode=True)

        # ---- Inception modules (Table 1) ----
        # 3a: 256 + 128 + 32 + 32 = 480? Wait, paper says:
        # 3a: 1x1=64, 3x3=128, 5x5=32, pool=32 -> 64+128+32+32=256
        self.inception3a = Inception(192, 64, 96, 128, 16, 32, 32)  # 256
        self.inception3b = Inception(256, 128, 128, 192, 32, 96, 64)  # 480
        self.maxpool3 = nn.MaxPool2d(3, stride=2, ceil_mode=True)

        # 4a: 1x1=192, 3x3=208, 5x5=48, pool=64 -> 512
        self.inception4a = Inception(480, 192, 96, 208, 16, 48, 64)  # 512
        # 4b: 1x1=160, 3x3=224, 5x5=64, pool=64 -> 512
        self.inception4b = Inception(512, 160, 112, 224, 24, 64, 64)  # 512
        # 4c: 1x1=128, 3x3=256, 5x5=64, pool=64 -> 512
        self.inception4c = Inception(512, 128, 128, 256, 24, 64, 64)  # 512
        # 4d: 1x1=112, 3x3=288, 5x5=64, pool=64 -> 528
        self.inception4d = Inception(512, 112, 144, 288, 32, 64, 64)  # 528
        # 4e: 1x1=256, 3x3=320, 5x5=128, pool=128 -> 832
        self.inception4e = Inception(528, 256, 160, 320, 32, 128, 128)  # 832
        self.maxpool4 = nn.MaxPool2d(3, stride=2, ceil_mode=True)

        # 5a: 1x1=256, 3x3=320, 5x5=128, pool=128 -> 832
        self.inception5a = Inception(832, 256, 160, 320, 32, 128, 128)  # 832
        # 5b: 1x1=384, 3x3=384, 5x5=128, pool=128 -> 1024
        self.inception5b = Inception(832, 384, 192, 384, 48, 128, 128)  # 1024

        # ---- Final layers ----
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(1024, num_classes)

        # ---- Auxiliary classifiers (only during training) ----
        if aux_logits:
            self.aux1 = InceptionAux(512, num_classes)   # after inception4a
            self.aux2 = InceptionAux(528, num_classes)   # after inception4d

        if init_weights:
            self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor):
        # Stem
        x = self.conv1(x)
        x = self.maxpool1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.maxpool2(x)

        # Inception 3a, 3b
        x = self.inception3a(x)
        x = self.inception3b(x)
        x = self.maxpool3(x)

        # Inception 4a
        x = self.inception4a(x)

        aux1 = None
        if self.aux_logits and self.training:
            aux1 = self.aux1(x)

        # Inception 4b, 4c, 4d
        x = self.inception4b(x)
        x = self.inception4c(x)
        x = self.inception4d(x)

        aux2 = None
        if self.aux_logits and self.training:
            aux2 = self.aux2(x)

        # Inception 4e, maxpool, 5a, 5b
        x = self.inception4e(x)
        x = self.maxpool4(x)
        x = self.inception5a(x)
        x = self.inception5b(x)

        # Final
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)

        if self.aux_logits and self.training:
            return x, aux1, aux2
        return x

    def get_num_params(self, non_embedding: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @classmethod
    def from_pretrained(cls, checkpoint_path: str, config: Config = None, strict: bool = True) -> "GoogLeNet":
        if config is None:
            config = get_config("smoke")
        model = cls(config)
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=strict)
        return model


# Convenience factory functions
def GoogLeNet_v1(config: Config = None, **kwargs) -> GoogLeNet:
    """Original GoogLeNet (Inception v1)"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"aux_logits": True, **kwargs})
    return GoogLeNet(config)


def InceptionV1(config: Config = None, **kwargs) -> GoogLeNet:
    """Alias for GoogLeNet"""
    return GoogLeNet_v1(config, **kwargs)


def build_model(config: Config = None) -> GoogLeNet:
    """Factory function."""
    if config is None:
        config = get_config("smoke")
    return GoogLeNet(config)


# ============================================================
# Example usage / smoke test
# ============================================================

if __name__ == "__main__":
    cfg = get_config("smoke")
    model = build_model(cfg)
    print(f"Model: GoogLeNet")
    print(f"Params: {model.get_num_params():,}")

    x = torch.randn(cfg.batch_size, 3, 32, 32)
    with torch.no_grad():
        y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print("✅ Smoke forward pass OK")