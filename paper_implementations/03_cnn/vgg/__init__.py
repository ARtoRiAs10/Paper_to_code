"""
VGG — Very Deep Convolutional Networks for Large-Scale Image Recognition (2014)

Reference: arXiv:1409.1556
Paper: "Very Deep Convolutional Networks for Large-Scale Image Recognition"
Authors: Karen Simonyan, Andrew Zisserman
Venue: ICLR 2015
"""

from .config import Config, get_config, CONFIGS
from .model import (
    VGG,
    VGG11,
    VGG11_LRN,
    VGG13,
    VGG16,
    VGG19,
    VGG16_BN,
    VGG19_BN,
    build_model,
    VGG_CONFIGS,
    make_layers,
)

__version__ = "0.1.0"
__all__ = [
    "Config",
    "get_config",
    "CONFIGS",
    "VGG",
    "VGG11",
    "VGG11_LRN",
    "VGG13",
    "VGG16",
    "VGG19",
    "VGG16_BN",
    "VGG19_BN",
    "build_model",
    "VGG_CONFIGS",
    "make_layers",
]

# Paper metadata (populated from paper.yaml)
PAPER_METADATA = {
    "title": "Very Deep Convolutional Networks for Large-Scale Image Recognition",
    "authors": ["Karen Simonyan", "Andrew Zisserman"],
    "year": 2014,
    "venue": "ICLR",
    "arxiv": "1409.1556",
    "pivotal_shift": "Showed that stacking many small 3x3 conv layers outperforms larger kernels; defined the VGG architecture family",
    "keywords": ["cnn", "vgg", "deep-networks", "imagenet", "3x3-conv"],
}