"""
AdaBoost — Freund & Schapire (1997)

Reference: "A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting"
"""

try:
    from .ada_boost import AdaBoost
except ImportError:  # optional scikit-learn dependency
    AdaBoost = None

__version__ = "0.1.0"
__all__ = ["AdaBoost"]

PAPER_METADATA = {
    "title": "A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting",
    "authors": ["Yoav Freund", "Robert E. Schapire"],
    "year": 1997,
    "venue": "Journal of Computer and System Sciences",
    "arxiv": "",
    "pivotal_shift": "Introduced AdaBoost, the first practical boosting algorithm with theoretical guarantees",
    "keywords": ["boosting", "ensemble", "adaboost", "decision-theoretic"],
}