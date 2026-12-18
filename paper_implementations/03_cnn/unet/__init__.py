"""
U-Net — Convolutional Networks for Biomedical Image Segmentation (2015)

Reference: arXiv:1505.04597
Paper: "U-Net: Convolutional Networks for Biomedical Image Segmentation"
Authors: Olaf Ronneberger, Philipp Fischer, Thomas Brox
Venue: MICCAI 2015
"""

from .config import Config, get_config, CONFIGS
from .model import UNet, DoubleConv, Down, Up, OutConv, build_model

__version__ = "0.1.0"
__all__ = [
    "Config", "get_config", "CONFIGS",
    "UNet", "DoubleConv", "Down", "Up", "OutConv",
    "build_model",
]

PAPER_METADATA = {
    "title": "U-Net: Convolutional Networks for Biomedical Image Segmentation",
    "authors": ["Olaf Ronneberger", "Philipp Fischer", "Thomas Brox"],
    "year": 2015,
    "venue": "MICCAI",
    "arxiv": "1505.04597",
    "pivotal_shift": "U-shaped encoder-decoder with skip connections for dense prediction; foundational for segmentation",
    "keywords": ["cnn", "unet", "segmentation", "encoder-decoder", "skip-connections", "biomedical"],
}