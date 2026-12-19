"""YOUR TASK — 04 Reflexion.

Implement the reflection loop. Read the README for hints.
Run: EXERCISE_IMPL=exercise pytest test_exercise.py -v
"""
from __future__ import annotations

from typing import Dict


def run_reflexion(env, llm, max_trials: int = 4) -> Dict:
    """Loop: llm.act(reflections) -> env.step(guess) -> llm.reflect(...) append.

    Return {'success', 'num_trials', 'trials', 'reflections'}.
    """
    raise NotImplementedError("TODO: implement the verbal self-reflection loop")


def run_no_reflection(env, llm, max_trials: int = 4) -> Dict:
    """Baseline: call llm.act([]) every trial (no accumulated reflections)."""
    raise NotImplementedError("TODO: implement the no-reflection baseline")
