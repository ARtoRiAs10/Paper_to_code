"""
Deep Residual Learning for Image Recognition — 2015

Reference: arXiv:1512.03385
Paper: "Deep Residual Learning for Image Recognition"
Authors: Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
Venue: CVPR 2016
"""

from __future__ import annotations
import torch
import torch.nn as nn
from config import Config, get_config


def conv3x3(in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, dilation: int = 1) -> nn.Conv2d:
    """3x3 convolution with padding."""
    return nn.Conv2d(
        in_planes, out_planes, kernel_size=3, stride=stride,
        padding=dilation, groups=groups, bias=False, dilation=dilation
    )


def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """1x1 convolution."""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    """Basic residual block for ResNet-18/34 (two 3x3 convs)."""

    expansion: int = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: nn.Module = None,
    ):
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError("BasicBlock only supports groups=1 and base_width=64")
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")

        # Paper Section 3.3: Two 3x3 conv layers
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    """Bottleneck residual block for ResNet-50/101/152 (1x1, 3x3, 1x1 convs)."""

    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: nn.Module = None,
    ):
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        width = int(planes * (base_width / 64.0)) * groups

        # Paper Section 3.3: 1x1, 3x3, 1x1 convs (bottleneck)
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet(nn.Module):
    """
    ResNet implementation.

    Paper section mapping:
    - Section 3.1: Plain Network -> Initial conv + maxpool (self.conv1, self.bn1, self.relu, self.maxpool)
    - Section 3.3: Residual Blocks -> BasicBlock (ResNet-18/34) or Bottleneck (ResNet-50/101/152)
    - Section 3.4: Identity Mapping -> Shortcut connections in forward()
    - Section 4.2: Implementation Details -> Weight initialization, stride placement

    Architecture configs (Table 1):
    - ResNet-18:  [2, 2, 2, 2]  BasicBlock
    - ResNet-34:  [3, 4, 6, 3]  BasicBlock
    - ResNet-50:  [3, 4, 6, 3]  Bottleneck
    - ResNet-101: [3, 4, 23, 3] Bottleneck
    - ResNet-152: [3, 8, 36, 3] Bottleneck
    """

    # Architecture configurations from paper Table 1
    ARCH_CONFIGS = {
        "resnet18":   {"block": BasicBlock,   "layers": [2, 2, 2, 2]},
        "resnet34":   {"block": BasicBlock,   "layers": [3, 4, 6, 3]},
        "resnet50":   {"block": Bottleneck,   "layers": [3, 4, 6, 3]},
        "resnet101":  {"block": Bottleneck,   "layers": [3, 4, 23, 3]},
        "resnet152":  {"block": Bottleneck,   "layers": [3, 8, 36, 3]},
    }

    def __init__(self, config: Config):
        super().__init__()
        self.config = config

        # ---- Model hyperparameters from config ----
        arch = config.model_kwargs.get("arch", "resnet18")
        num_classes = config.model_kwargs.get("num_classes", 1000)
        zero_init_residual = config.model_kwargs.get("zero_init_residual", False)
        groups = config.model_kwargs.get("groups", 1)
        width_per_group = config.model_kwargs.get("width_per_group", 64)
        replace_stride_with_dilation = config.model_kwargs.get("replace_stride_with_dilation", None)
        norm_layer = config.model_kwargs.get("norm_layer", nn.BatchNorm2d)

        if arch not in self.ARCH_CONFIGS:
            raise ValueError(f"Unknown architecture: {arch}. Available: {list(self.ARCH_CONFIGS.keys())}")

        block = self.ARCH_CONFIGS[arch]["block"]
        layers = self.ARCH_CONFIGS[arch]["layers"]

        self._norm_layer = norm_layer
        self.inplanes = 64
        self.dilation = 1

        if replace_stride_with_dilation is None:
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError("replace_stride_with_dilation should be None or a 3-element tuple")

        self.groups = groups
        self.base_width = width_per_group

        # ---- Initial layers (Section 3.1) ----
        # Paper: "7x7 conv, 64, stride 2" + "3x3 max pool, stride 2"
        # For CIFAR (32x32): use 3x3 conv, stride 1, no maxpool
        if config.model_kwargs.get("cifar_stem", False):
            self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=3, stride=1, padding=1, bias=False)
            self.maxpool = nn.Identity()
        else:
            self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)

        # ---- Residual layers ----
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2,
                                       dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2,
                                       dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2,
                                       dilate=replace_stride_with_dilation[2])

        # ---- Final layers ----
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # Weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Zero-initialize the last BN in each residual branch (improves accuracy by 0.2-0.3%)
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

        self.arch = arch

    def _make_layer(
        self,
        block: type,
        planes: int,
        blocks: int,
        stride: int = 1,
        dilate: bool = False,
    ) -> nn.Sequential:
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation

        if dilate:
            self.dilation *= stride
            stride = 1

        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        layers = []
        layers.append(
            block(
                self.inplanes, planes, stride, downsample, self.groups,
                self.base_width, previous_dilation, norm_layer
            )
        )
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(
                block(
                    self.inplanes, planes, groups=self.groups,
                    base_width=self.base_width, dilation=self.dilation,
                    norm_layer=norm_layer
                )
            )

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with identity shortcuts (Paper Section 3.4).

        Args:
            x: Input tensor (batch, 3, H, W)

        Returns:
            Logits (batch, num_classes)
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

    def get_num_params(self, non_embedding: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @classmethod
    def from_pretrained(cls, checkpoint_path: str, config: Config = None, strict: bool = True) -> "ResNet":
        if config is None:
            config = get_config("smoke")
        model = cls(config)
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=strict)
        return model


# Convenience factory functions
def ResNet18(config: Config = None, **kwargs) -> ResNet:
    """ResNet-18 (BasicBlock, [2,2,2,2])"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"arch": "resnet18", **kwargs})
    return ResNet(config)


def ResNet34(config: Config = None, **kwargs) -> ResNet:
    """ResNet-34 (BasicBlock, [3,4,6,3])"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"arch": "resnet34", **kwargs})
    return ResNet(config)


def ResNet50(config: Config = None, **kwargs) -> ResNet:
    """ResNet-50 (Bottleneck, [3,4,6,3])"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"arch": "resnet50", **kwargs})
    return ResNet(config)


def ResNet101(config: Config = None, **kwargs) -> ResNet:
    """ResNet-101 (Bottleneck, [3,4,23,3])"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"arch": "resnet101", **kwargs})
    return ResNet(config)


def ResNet152(config: Config = None, **kwargs) -> ResNet:
    """ResNet-152 (Bottleneck, [3,8,36,3])"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"arch": "resnet152", **kwargs})
    return ResNet(config)


def build_model(config: Config = None) -> ResNet:
    """Factory function - defaults to ResNet-18."""
    if config is None:
        config = get_config("smoke")
    return ResNet(config)


# ============================================================
# Example usage / smoke test
# ============================================================

if __name__ == "__main__":
    cfg = get_config("smoke")
    model = build_model(cfg)
    print(f"Model: ResNet ({cfg.model_kwargs.get('arch', 'resnet18')})")
    print(f"Params: {model.get_num_params():,}")

    # Forward pass
    x = torch.randn(cfg.batch_size, 3, 32, 32)
    with torch.no_grad():
        y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print("✅ Smoke forward pass OK")