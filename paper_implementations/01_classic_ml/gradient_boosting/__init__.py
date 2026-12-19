"""
Gradient Boosting Machine — Friedman (2001)

Reference: "Greedy Function Approximation: A Gradient Boosting Machine"
"""

from .GBM import GradientBoostingRegressor

GradientBoostingMachine = GradientBoostingRegressor

__version__ = "0.1.0"
__all__ = ["GradientBoostingRegressor", "GradientBoostingMachine"]

PAPER_METADATA = {
    "title": "Greedy Function Approximation: A Gradient Boosting Machine",
    "authors": ["Jerome H. Friedman"],
    "year": 2001,
    "venue": "Annals of Statistics",
    "arxiv": "",
    "pivotal_shift": "Framed boosting as gradient descent in function space, enabling general loss functions",
    "keywords": ["gradient-boosting", "ensemble", "functional-gradient-descent", "gbm"],
}