"""YOUR TASK — 05 Toolformer.

Implement the self-supervised tool-annotation step. Read the README.
Run: EXERCISE_IMPL=exercise pytest test_exercise.py -v
"""
from __future__ import annotations

from typing import Dict


def compute_loss(text: str, target: str) -> float:
    """Toy loss: 0 if `target` appears in `text`, else 1."""
    raise NotImplementedError("TODO: implement toy loss")


def annotate_example(llm, text: str, target: str, tools: Dict, threshold: float = 0.5) -> Dict:
    """Insert tool call + result only where it reduces the loss by >= threshold.

    Return {'annotated', 'kept_calls', 'loss_before', 'loss_after'}.
    """
    raise NotImplementedError("TODO: annotate API calls that help")
