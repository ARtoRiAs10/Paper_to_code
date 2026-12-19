"""Tests for 05 Toolformer."""
import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

impl = importlib.import_module(os.environ.get("EXERCISE_IMPL", "solution"))

from mock_llm import CalculatorTool, MockToolformerLLM, SearchTool


def tools():
    return {"calculator": CalculatorTool(), "search": SearchTool()}


def test_compute_loss():
    assert impl.compute_loss("answer is 42", "42") == 0.0
    assert impl.compute_loss("nothing here", "42") == 1.0


def test_annotates_helpful_calculator_call():
    llm = MockToolformerLLM()
    text = "The result of 6*7 is unknown."
    res = impl.annotate_example(llm, text, "42", tools(), threshold=0.5)
    assert res["loss_before"] == 1.0
    assert res["loss_after"] == 0.0
    assert "42" in res["annotated"]
    assert "calculator(6*7)" in res["annotated"]
    assert len(res["kept_calls"]) == 1
    assert res["kept_calls"][0]["result"] == "42"


def test_drops_unhelpful_call():
    llm = MockToolformerLLM()
    text = "The result of 6*7 is unknown."
    res = impl.annotate_example(llm, text, "99", tools(), threshold=0.5)
    assert res["kept_calls"] == []
    assert res["annotated"] == text
    assert res["loss_after"] == res["loss_before"] == 1.0


def test_annotates_search_call():
    llm = MockToolformerLLM()
    text = "The capital of France is unknown."
    res = impl.annotate_example(llm, text, "Paris", tools(), threshold=0.5)
    assert res["loss_after"] == 0.0
    assert "search(capital of france)" in res["annotated"]
    assert "Paris" in res["annotated"]


def test_unknown_tool_is_skipped():
    llm = MockToolformerLLM()
    text = "The result of 6*7 is unknown."
    res = impl.annotate_example(llm, text, "42", {}, threshold=0.5)
    assert res["kept_calls"] == []
