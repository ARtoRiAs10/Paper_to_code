"""
Very Deep Convolutional Networks for Large-Scale Image Recognition — 2014

Reference: arXiv:1409.1556
Paper: "Very Deep Convolutional Networks for Large-Scale Image Recognition"
Authors: Karen Simonyan, Andrew Zisserman
Venue: ICLR 2015
"""

from __future__ import annotations
import torch
import torch.nn as nn
from config import Config, get_config


# VGG configurations from the paper (Table 1)
VGG_CONFIGS = {
    "A":  [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],           # VGG-11
    "A-LRN": [64, "LRN", "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],  # VGG-11 with LRN
    "B":  [64, 64, "M", 128, 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],   # VGG-13
    "C":  [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"],  # VGG-16
    "D":  [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"],  # VGG-16 (D)
    "E":  [64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M", 512, 512, 512, 512, "M", 512, 512, 512, 512, "M"],  # VGG-19
}


def make_layers(cfg: list, batch_norm: bool = False, in_channels: int = 3) -> nn.Sequential:
    """
    Create convolutional layers from configuration.

    Args:
        cfg: List of layer specifications (int for channels, "M" for MaxPool, "LRN" for LocalResponseNorm)
        batch_norm: Whether to use BatchNorm after each conv
        in_channels: Input channels (3 for RGB)

    Returns:
        nn.Sequential of conv layers
    """
    layers = []
    for v in cfg:
        if v == "M":
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        elif v == "LRN":
            # Local Response Normalization (used in VGG-A-LRN)
            layers.append(nn.LocalResponseNorm(size=5, alpha=0.0001, beta=0.75, k=2))
        else:
            # v is number of output channels
            conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
            if batch_norm:
                layers.extend([conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)])
            else:
                layers.extend([conv2d, nn.ReLU(inplace=True)])
            in_channels = v
    return nn.Sequential(*layers)


class VGG(nn.Module):
    """
    VGG Network implementation.

    Paper section mapping:
    - Section 2.1: ConvNet Configurations (Table 1) -> VGG_CONFIGS dict
    - Section 2.2: Implementation Details -> _init_weights, make_layers
    - Section 3: Classification Framework -> forward, classifier head

    Config variants (from paper Table 1):
    - A (11 weight layers): VGG-11
    - A-LRN (11 weight layers + LRN): VGG-11-LRN
    - B (13 weight layers): VGG-13
    - C (16 weight layers): VGG-16
    - D (16 weight layers, 3x3 conv throughout): VGG-16 (preferred)
    - E (19 weight layers): VGG-19
    """

    def __init__(self, config: Config):
        super().__init__()
        self.config = config

        # ---- Model hyperparameters from config ----
        variant = config.model_kwargs.get("variant", "D")  # A, A-LRN, B, C, D, E
        batch_norm = config.model_kwargs.get("batch_norm", False)
        num_classes = config.model_kwargs.get("num_classes", 1000)
        dropout = config.model_kwargs.get("dropout", 0.5)
        in_channels = config.model_kwargs.get("in_channels", 3)

        # Store for reference
        self.variant = variant
        self.batch_norm = batch_norm

        # ---- Feature extractor (convolutional layers) ----
        if variant not in VGG_CONFIGS:
            raise ValueError(f"Unknown VGG variant: {variant}. Available: {list(VGG_CONFIGS.keys())}")

        self.features = make_layers(VGG_CONFIGS[variant], batch_norm=batch_norm, in_channels=in_channels)

        # ---- Classifier (fully connected layers) ----
        # After 5 maxpools on 224x224: 224 / 2^5 = 7x7 feature map
        # For CIFAR (32x32): 32 / 2^5 = 1x1 feature map
        # We'll use adaptive pooling to handle both
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))

        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, num_classes),
        )

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        """Weight initialization matching paper (Section 2.2)."""
        if isinstance(module, nn.Conv2d):
            # "We initialize the weights in all layers by sampling from a zero-mean Gaussian
            # distribution with standard deviation 0.01"
            nn.init.normal_(module.weight, mean=0, std=0.01)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0, std=0.01)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.constant_(module.weight, 1)
            nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, channels, height, width)

        Returns:
            Logits of shape (batch, num_classes)
        """
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def get_num_params(self, non_embedding: bool = True) -> int:
        """Return number of parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @classmethod
    def from_pretrained(cls, checkpoint_path: str, config: Config = None, strict: bool = True) -> "VGG":
        """Load model from checkpoint."""
        if config is None:
            config = get_config("smoke")
        model = cls(config)
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=strict)
        return model


# Convenience factory functions for each variant
def VGG11(config: Config = None, **kwargs) -> VGG:
    """VGG-11 (config A)"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"variant": "A", **kwargs})
    return VGG(config)


def VGG11_LRN(config: Config = None, **kwargs) -> VGG:
    """VGG-11 with LRN (config A-LRN)"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"variant": "A-LRN", **kwargs})
    return VGG(config)


def VGG13(config: Config = None, **kwargs) -> VGG:
    """VGG-13 (config B)"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"variant": "B", **kwargs})
    return VGG(config)


def VGG16(config: Config = None, **kwargs) -> VGG:
    """VGG-16 (config D) - most commonly used"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"variant": "D", **kwargs})
    return VGG(config)


def VGG19(config: Config = None, **kwargs) -> VGG:
    """VGG-19 (config E)"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"variant": "E", **kwargs})
    return VGG(config)


def VGG16_BN(config: Config = None, **kwargs) -> VGG:
    """VGG-16 with Batch Normalization"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"variant": "D", "batch_norm": True, **kwargs})
    return VGG(config)


def VGG19_BN(config: Config = None, **kwargs) -> VGG:
    """VGG-19 with Batch Normalization"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"variant": "E", "batch_norm": True, **kwargs})
    return VGG(config)


# Alias for backwards compatibility
Vgg = VGG  # The scaffold created this name


def build_model(config: Config = None) -> VGG:
    """Factory function - defaults to VGG-16."""
    if config is None:
        config = get_config("smoke")
    return VGG(config)


# ============================================================
# Example usage / smoke test
# ============================================================

if __name__ == "__main__":
    cfg = get_config("smoke")
    # Override for smoke test: smaller model, CIFAR-like
    cfg.model_kwargs.update({
        "variant": "A",  # VGG-11 (smallest)
        "num_classes": 10,
        "in_channels": 3,
    })
    model = build_model(cfg)
    print(f"Model: VGG-{cfg.model_kwargs['variant']}")
    print(f"Params: {model.get_num_params():,}")

    # Forward pass with CIFAR-like input (32x32)
    x = torch.randn(cfg.batch_size, 3, 32, 32)
    with torch.no_grad():
        y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print("✅ Smoke forward pass OK")