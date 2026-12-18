"""
Densely Connected Convolutional Networks — 2017

Reference: arXiv:1608.06993
Paper: "Densely Connected Convolutional Networks"
Authors: Gao Huang, Zhuang Liu, Laurens van der Maaten, Kilian Q. Weinberger
Venue: CVPR 2017
"""

from __future__ import annotations
import torch
import torch.nn as nn
from config import Config, get_config


class _DenseLayer(nn.Module):
    """DenseNet layer: BN -> ReLU -> 1x1 Conv -> BN -> ReLU -> 3x3 Conv."""

    def __init__(
        self,
        num_input_features: int,
        growth_rate: int,
        bn_size: int,
        drop_rate: float,
        memory_efficient: bool = False,
    ):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(num_input_features)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(
            num_input_features, bn_size * growth_rate,
            kernel_size=1, stride=1, bias=False
        )
        self.norm2 = nn.BatchNorm2d(bn_size * growth_rate)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            bn_size * growth_rate, growth_rate,
            kernel_size=3, stride=1, padding=1, bias=False
        )
        self.drop_rate = float(drop_rate)
        self.memory_efficient = memory_efficient

    def forward(self, *prev_features):
        # Concatenate all previous features
        x = torch.cat(prev_features, 1)

        # Bottleneck: 1x1 conv
        x = self.norm1(x)
        x = self.relu1(x)
        x = self.conv1(x)

        # 3x3 conv
        x = self.norm2(x)
        x = self.relu2(x)
        x = self.conv2(x)

        if self.drop_rate > 0:
            x = nn.functional.dropout(x, p=self.drop_rate, training=self.training)

        return x


class _DenseBlock(nn.ModuleDict):
    """Dense Block: multiple dense layers."""

    def __init__(
        self,
        num_layers: int,
        num_input_features: int,
        growth_rate: int,
        bn_size: int,
        drop_rate: float,
        memory_efficient: bool = False,
    ):
        super().__init__()
        for i in range(num_layers):
            layer = _DenseLayer(
                num_input_features + i * growth_rate,
                growth_rate,
                bn_size,
                drop_rate,
                memory_efficient,
            )
            self.add_module(f"denselayer{i + 1}", layer)

    def forward(self, init_features: torch.Tensor) -> torch.Tensor:
        features = [init_features]
        for layer in self.values():
            new_features = layer(*features)
            features.append(new_features)
        return torch.cat(features, 1)


class _Transition(nn.Sequential):
    """Transition layer between dense blocks: BN -> ReLU -> 1x1 Conv -> 2x2 AvgPool."""

    def __init__(self, num_input_features: int, num_output_features: int):
        super().__init__()
        self.add_module("norm", nn.BatchNorm2d(num_input_features))
        self.add_module("relu", nn.ReLU(inplace=True))
        self.add_module("conv", nn.Conv2d(num_input_features, num_output_features, kernel_size=1, stride=1, bias=False))
        self.add_module("pool", nn.AvgPool2d(kernel_size=2, stride=2))


class DenseNet(nn.Module):
    """
    DenseNet implementation.

    Paper section mapping:
    - Section 3.1: Dense Connectivity -> _DenseLayer, _DenseBlock (each layer connects to all subsequent)
    - Section 3.2: Composite Function -> BN-ReLU-Conv(1x1)-BN-ReLU-Conv(3x3)
    - Section 3.3: Transition Layers -> _Transition (reduce feature map size)
    - Section 3.4: Network Architecture -> DenseNet class with 4 dense blocks
    - Section 4: Implementation Details -> Weight initialization, dropout

    Architecture configs (Table 1):
    - DenseNet-121: growth_rate=32, block_layers=[6, 12, 24, 16]
    - DenseNet-169: growth_rate=32, block_layers=[6, 12, 32, 32]
    - DenseNet-201: growth_rate=32, block_layers=[6, 12, 48, 32]
    - DenseNet-161: growth_rate=48, block_layers=[6, 12, 36, 24]
    """

    ARCH_CONFIGS = {
        "densenet121": {"growth_rate": 32, "block_layers": [6, 12, 24, 16]},
        "densenet169": {"growth_rate": 32, "block_layers": [6, 12, 32, 32]},
        "densenet201": {"growth_rate": 32, "block_layers": [6, 12, 48, 32]},
        "densenet161": {"growth_rate": 48, "block_layers": [6, 12, 36, 24]},
    }

    def __init__(self, config: Config):
        super().__init__()
        self.config = config

        arch = config.model_kwargs.get("arch", "densenet121")
        num_classes = config.model_kwargs.get("num_classes", 1000)
        growth_rate = config.model_kwargs.get("growth_rate", 32)
        block_layers = config.model_kwargs.get("block_layers", [6, 12, 24, 16])
        num_init_features = config.model_kwargs.get("num_init_features", 64)
        bn_size = config.model_kwargs.get("bn_size", 4)
        drop_rate = config.model_kwargs.get("drop_rate", 0.0)
        memory_efficient = config.model_kwargs.get("memory_efficient", False)

        if arch in self.ARCH_CONFIGS:
            growth_rate = self.ARCH_CONFIGS[arch]["growth_rate"]
            block_layers = self.ARCH_CONFIGS[arch]["block_layers"]

        # ---- Initial convolution ----
        # Paper: 7x7 conv, 64, stride 2 -> 3x3 maxpool (for ImageNet)
        # For CIFAR: 3x3 conv, stride 1, no maxpool
        if config.model_kwargs.get("cifar_stem", False):
            self.features = nn.Sequential(
                nn.Conv2d(3, num_init_features, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(num_init_features),
                nn.ReLU(inplace=True),
            )
        else:
            self.features = nn.Sequential(
                nn.Conv2d(3, num_init_features, kernel_size=7, stride=2, padding=3, bias=False),
                nn.BatchNorm2d(num_init_features),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            )

        # ---- Dense Blocks ----
        num_features = num_init_features
        for i, num_layers in enumerate(block_layers):
            block = _DenseBlock(
                num_layers=num_layers,
                num_input_features=num_features,
                growth_rate=growth_rate,
                bn_size=bn_size,
                drop_rate=drop_rate,
            )
            self.features.add_module(f"denseblock{i + 1}", block)
            num_features = num_features + num_layers * growth_rate

            # Add transition layer (except after last block)
            if i != len(block_layers) - 1:
                trans = _Transition(num_input_features=num_features, num_output_features=num_features // 2)
                self.features.add_module(f"transition{i + 1}", trans)
                num_features = num_features // 2

        # Final batch norm
        self.features.add_module("norm5", nn.BatchNorm2d(num_features))
        self.features.add_module("relu5", nn.ReLU(inplace=True))

        # Classifier
        self.classifier = nn.Linear(num_features, num_classes)

        # Weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.constant_(m.bias, 0)

        self.arch = arch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.features(x)
        out = nn.functional.adaptive_avg_pool2d(features, (1, 1))
        out = torch.flatten(out, 1)
        out = self.classifier(out)
        return out

    def get_num_params(self, non_embedding: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @classmethod
    def from_pretrained(cls, checkpoint_path: str, config: Config = None, strict: bool = True) -> "DenseNet":
        if config is None:
            config = get_config("smoke")
        model = cls(config)
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=strict)
        return model


# Convenience factory functions
def DenseNet121(config: Config = None, **kwargs) -> DenseNet:
    """DenseNet-121 (growth_rate=32, block_layers=[6,12,24,16])"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"arch": "densenet121", **kwargs})
    return DenseNet(config)


def DenseNet169(config: Config = None, **kwargs) -> DenseNet:
    """DenseNet-169 (growth_rate=32, block_layers=[6,12,32,32])"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"arch": "densenet169", **kwargs})
    return DenseNet(config)


def DenseNet201(config: Config = None, **kwargs) -> DenseNet:
    """DenseNet-201 (growth_rate=32, block_layers=[6,12,48,32])"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"arch": "densenet201", **kwargs})
    return DenseNet(config)


def DenseNet161(config: Config = None, **kwargs) -> DenseNet:
    """DenseNet-161 (growth_rate=48, block_layers=[6,12,36,24])"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"arch": "densenet161", **kwargs})
    return DenseNet(config)


def build_model(config: Config = None) -> DenseNet:
    """Factory function - defaults to DenseNet-121."""
    if config is None:
        config = get_config("smoke")
    return DenseNet(config)


# ============================================================
# Example usage / smoke test
# ============================================================

if __name__ == "__main__":
    cfg = get_config("smoke")
    model = build_model(cfg)
    print(f"Model: DenseNet ({cfg.model_kwargs.get('arch', 'densenet121')})")
    print(f"Params: {model.get_num_params():,}")

    x = torch.randn(cfg.batch_size, 3, 32, 32)
    with torch.no_grad():
        y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print("✅ Smoke forward pass OK")