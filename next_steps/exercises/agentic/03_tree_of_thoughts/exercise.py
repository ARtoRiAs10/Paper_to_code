"""YOUR TASK — 03 Tree-of-Thoughts.

Implement beam search over thought states. Read the README for hints.
Run: EXERCISE_IMPL=exercise pytest test_exercise.py -v
"""
from __future__ import annotations

from typing import Callable, Dict, List


def beam_search(
    start,
    goal,
    propose_fn: Callable[[object], List],
    score_fn: Callable[[object, object], float],
    beam_width: int = 2,
    max_depth: int = 6,
) -> Dict:
    """Beam search over thought states.

    Return {'path': [...], 'nodes_expanded': int, 'success': bool, 'depth': int}.
    """
    raise NotImplementedError("TODO: implement beam search over thought states")


def tot_search(llm, start, goal, beam_width: int = 2, max_depth: int = 6) -> Dict:
    """Use ``llm.propose_thoughts(state)`` and ``llm.score_thought(state, goal)``."""
    raise NotImplementedError("TODO: adapt beam_search to the mock ToT LLM")
