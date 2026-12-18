"""
Shim for backwards compatibility.
This package has moved to paper_implementations.01_classic_ml.adaboost
"""
import warnings
warnings.warn(
    "ml_research_paper.Classic paper.Ada_Boost has moved to "
    "paper_implementations.01_classic_ml.adaboost",
    DeprecationWarning,
    stacklevel=2
)

from paper_implementations.01_classic_ml.adaboost import *

__all__ = ["AdaBoost"]