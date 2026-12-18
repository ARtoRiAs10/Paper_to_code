"""
Shim for backwards compatibility.
This package has moved to paper_implementations.01_classic_ml.backpropagation
"""
import warnings
warnings.warn(
    "ml_research_paper.Classic paper.Backpropagation has moved to "
    "paper_implementations.01_classic_ml.backpropagation",
    DeprecationWarning,
    stacklevel=2
)

from paper_implementations.01_classic_ml.backpropagation import *

__all__ = ["Layer", "NeuralNetwork", "sigmoid", "sigmoid_derivative", "mse_loss", "mse_derivative"]