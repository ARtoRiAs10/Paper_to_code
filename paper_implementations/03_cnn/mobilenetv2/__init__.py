"""
MobileNetV2 — Inverted Residuals and Linear Bottlenecks (2018)

Reference: arXiv:1801.04381
Paper: "MobileNetV2: Inverted Residuals and Linear Bottlenecks"
Authors: Mark Sandler, Andrew Howard, Menglong Zhu, Andrey Zhmoginov, Liang-Chieh Chen
Venue: CVPR 2018
"""

from .config import Config, get_config, CONFIGS
from .model import MobileNetV2, InvertedResidual, ConvBNReLU, build_model

__version__ = "0.1.0"
__all__ = [
    "Config", "get_config", "CONFIGS",
    "MobileNetV2", "InvertedResidual", "ConvBNReLU",
    "build_model",
]

PAPER_METADATA = {
    "title": "MobileNetV2: Inverted Residuals and Linear Bottlenecks",
    "authors": ["Mark Sandler", "Andrew Howard", "Menglong Zhu", "Andrey Zhmoginov", "Liang-Chieh Chen"],
    "year": 2018,
    "venue": "CVPR",
    "arxiv": "1801.04381",
    "pivotal_shift": "Inverted residuals with linear bottlenecks; efficient mobile architecture with depthwise separable convolutions",
    "keywords": ["cnn", "mobilenetv2", "depthwise-separable", "inverted-residuals", "mobile"],
}