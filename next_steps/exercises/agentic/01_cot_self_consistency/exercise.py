"""YOUR TASK — 01 Chain-of-Thought + Self-Consistency.

Implement the four functions below. Read the README for hints.
Run: EXERCISE_IMPL=exercise pytest test_exercise.py -v
"""
from __future__ import annotations

from typing import Dict, List


def build_cot_prompt(question: str) -> str:
    """Return a prompt that elicits step-by-step reasoning before the answer."""
    raise NotImplementedError("TODO: build the CoT prompt")


def extract_answer(text: str) -> str:
    """Extract the final answer from a reasoning trace.

    Handle 'Final Answer: X', 'Answer: X', '#### X', else last number.
    """
    raise NotImplementedError("TODO: parse the final answer")


def majority_vote(answers: List[str]):
    """Return (most_common_answer, counts_dict); deterministic tie-break."""
    raise NotImplementedError("TODO: count votes and pick the majority")


def solve_with_consistency(question: str, llm, k: int = 5) -> Dict:
    """Sample k traces with seeds 0..k-1, extract answers, majority vote."""
    raise NotImplementedError("TODO: sample k, extract, vote")
