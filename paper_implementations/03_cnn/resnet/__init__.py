"""
ResNet — Deep Residual Learning for Image Recognition (2015)

Reference: arXiv:1512.03385
Paper: "Deep Residual Learning for Image Recognition"
Authors: Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
Venue: CVPR 2016
"""

from .config import Config, get_config, CONFIGS
from .model import (
    ResNet,
    ResNet18,
    ResNet34,
    ResNet50,
    ResNet101,
    ResNet152,
    BasicBlock,
    Bottleneck,
    build_model,
)

__version__ = "0.1.0"
__all__ = [
    "Config",
    "get_config",
    "CONFIGS",
    "ResNet",
    "ResNet18",
    "ResNet34",
    "ResNet50",
    "ResNet101",
    "ResNet152",
    "BasicBlock",
    "Bottleneck",
    "build_model",
]

# Paper metadata (populated from paper.yaml)
PAPER_METADATA = {
    "title": "Deep Residual Learning for Image Recognition",
    "authors": ["Kaiming He", "Xiangyu Zhang", "Shaoqing Ren", "Jian Sun"],
    "year": 2015,
    "venue": "CVPR",
    "arxiv": "1512.03385",
    "pivotal_shift": "Enabled training of 100+ layer networks via residual connections with identity shortcuts",
    "keywords": ["cnn", "resnet", "residual", "skip-connections", "imagenet"],
}