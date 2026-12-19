"""Tests for 01 CoT + Self-Consistency."""
import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

impl = importlib.import_module(os.environ.get("EXERCISE_IMPL", "solution"))

from mock_llm import MockLLM


def test_build_cot_prompt_contains_cue():
    prompt = impl.build_cot_prompt("What is 2 + 2?")
    assert "step by step" in prompt.lower()
    assert "2 + 2" in prompt


def test_extract_answer_formats():
    assert impl.extract_answer("blah\nAnswer: 42") == "42"
    assert impl.extract_answer("...\nFinal Answer: Paris.") == "Paris"
    assert impl.extract_answer("#### 123") == "123"
    assert impl.extract_answer("1 + 2 = 3") == "3"


def test_majority_vote_clear_winner():
    ans, counts = impl.majority_vote(["7", "7", "8", "7", "9"])
    assert ans == "7"
    assert counts["7"] == 3


def test_majority_vote_tie_deterministic():
    a1, _ = impl.majority_vote(["b", "a"])
    a2, _ = impl.majority_vote(["a", "b"])
    assert a1 == a2 == "a"  # lexicographic tie-break


def test_majority_vote_empty():
    ans, counts = impl.majority_vote([])
    assert ans is None and counts == {}


def test_solve_with_consistency_answers_math():
    llm = MockLLM()
    result = impl.solve_with_consistency("Compute 3 + 4", llm, k=5)
    assert result["answer"] == "7"
    assert result["k"] == 5
    assert len(result["traces"]) == 5
    # at least 3 of 5 sampled answers agree on 7
    assert result["counts"].get("7", 0) >= 3


def test_solve_with_consistency_k1_matches_single_sample():
    llm = MockLLM()
    r = impl.solve_with_consistency("Compute 6 * 7", llm, k=1)
    assert r["answer"] == "42"
