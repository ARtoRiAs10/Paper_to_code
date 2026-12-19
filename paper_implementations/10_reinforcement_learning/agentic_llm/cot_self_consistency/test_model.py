import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from model import (build_cot_prompt, extract_answer, majority_vote,
                   MockMathLLM, solve_with_consistency)


def test_prompt_contains_cue():
    p = build_cot_prompt("What is 2 + 2?")
    assert "step by step" in p.lower() and "2 + 2" in p


def test_extract_answer_formats():
    assert extract_answer("blah\nAnswer: 42") == "42"
    assert extract_answer("#### 123") == "123"
    assert extract_answer("1 + 2 = 3") == "3"


def test_majority_vote():
    ans, counts = majority_vote(["7", "7", "8", "7", "9"])
    assert ans == "7" and counts["7"] == 3
    a1, _ = majority_vote(["b", "a"]); a2, _ = majority_vote(["a", "b"])
    assert a1 == a2 == "a"
    assert majority_vote([]) == (None, {})


def test_self_consistency_recovers_correct_answer():
    res = solve_with_consistency("Compute 3 + 4", MockMathLLM(), k=5)
    assert res["answer"] == "7"
    assert len(res["traces"]) == 5
    assert res["counts"].get("7", 0) >= 3


def test_k1_single_sample():
    res = solve_with_consistency("Compute 6 * 7", MockMathLLM(), k=1)
    assert res["answer"] == "42"
