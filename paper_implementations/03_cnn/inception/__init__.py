"""
Inception (GoogLeNet) — Going Deeper with Convolutions (2014)

Reference: arXiv:1409.4842
Paper: "Going Deeper with Convolutions"
Authors: Christian Szegedy, Wei Liu, Yangqing Jia, Pierre Sermanet, Scott Reed,
         Dragomir Anguelov, Dumitru Erhan, Vincent Vanhoucke, Andrew Rabinovich
Venue: CVPR 2015
"""

from .config import Config, get_config, CONFIGS
from .model import GoogLeNet, Inception, InceptionAux, GoogLeNet_v1, InceptionV1, build_model

__version__ = "0.1.0"
__all__ = [
    "Config",
    "get_config",
    "CONFIGS",
    "GoogLeNet",
    "Inception",
    "InceptionAux",
    "GoogLeNet_v1",
    "InceptionV1",
    "build_model",
]

PAPER_METADATA = {
    "title": "Going Deeper with Convolutions",
    "authors": ["Christian Szegedy", "Wei Liu", "Yangqing Jia", "Pierre Sermanet", "Scott Reed", "Dragomir Anguelov", "Dumitru Erhan", "Vincent Vanhoucke", "Andrew Rabinovich"],
    "year": 2014,
    "venue": "CVPR",
    "arxiv": "1409.4842",
    "pivotal_shift": "Introduced Inception modules with multi-scale convolutions; won ILSVRC 2014 classification",
    "keywords": ["cnn", "inception", "googlenet", "multi-scale", "imagenet"],
}