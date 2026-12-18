"""
Backpropagation — Rumelhart, Hinton & Williams (1986)

Reference: "Learning representations by back-propagating errors"
"""

from .implementation import Layer, NeuralNetwork, sigmoid, sigmoid_derivative, mse_loss, mse_derivative

__version__ = "0.1.0"
__all__ = ["Layer", "NeuralNetwork", "sigmoid", "sigmoid_derivative", "mse_loss", "mse_derivative"]

PAPER_METADATA = {
    "title": "Learning representations by back-propagating errors",
    "authors": ["David E. Rumelhart", "Geoffrey E. Hinton", "Ronald J. Williams"],
    "year": 1986,
    "venue": "Nature",
    "arxiv": "",
    "pivotal_shift": "Made training of multi-layer neural networks practical via backpropagation",
    "keywords": ["backpropagation", "neural-networks", "gradient-descent", "multilayer-perceptron"],
}