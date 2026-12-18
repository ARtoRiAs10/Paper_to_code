"""
Shim for backwards compatibility.
This package has moved to paper_implementations.01_classic_ml.gradient_boosting
"""
import warnings
warnings.warn(
    "ml_research_paper.Classic paper.Gradient-Boost-Machine has moved to "
    "paper_implementations.01_classic_ml.gradient_boosting",
    DeprecationWarning,
    stacklevel=2
)
from paper_implementations.01_classic_ml.gradient_boosting import *
__all__ = ["GradientBoostingMachine"]
