"""
DenseNet — Densely Connected Convolutional Networks (2017)

Reference: arXiv:1608.06993
Paper: "Densely Connected Convolutional Networks"
Authors: Gao Huang, Zhuang Liu, Laurens van der Maaten, Kilian Q. Weinberger
Venue: CVPR 2017
"""

from .config import Config, get_config, CONFIGS
from .model import DenseNet, DenseNet121, DenseNet169, DenseNet201, DenseNet161, build_model

__version__ = "0.1.0"
__all__ = [
    "Config", "get_config", "CONFIGS",
    "DenseNet", "DenseNet121", "DenseNet169", "DenseNet201", "DenseNet161",
    "build_model",
]

PAPER_METADATA = {
    "title": "Densely Connected Convolutional Networks",
    "authors": ["Gao Huang", "Zhuang Liu", "Laurens van der Maaten", "Kilian Q. Weinberger"],
    "year": 2017,
    "venue": "CVPR",
    "arxiv": "1608.06993",
    "pivotal_shift": "Dense connectivity pattern where each layer connects to all subsequent layers; improved gradient flow and feature reuse",
    "keywords": ["cnn", "densenet", "dense-connections", "feature-reuse", "imagenet"],
}