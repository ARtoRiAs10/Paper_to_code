import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from model import (CalculatorTool, SearchTool, MockToolformerLLM,
                   compute_loss, annotate_example)


def tools():
    return {"calculator": CalculatorTool(), "search": SearchTool()}


def test_compute_loss():
    assert compute_loss("answer 42", "42") == 0.0
    assert compute_loss("nothing", "42") == 1.0


def test_helpful_calculator_call_kept():
    res = annotate_example(MockToolformerLLM(), "The result of 6*7 is unknown.", "42", tools())
    assert res["loss_before"] == 1.0 and res["loss_after"] == 0.0
    assert "calculator(6*7)" in res["annotated"] and "42" in res["annotated"]
    assert len(res["kept_calls"]) == 1


def test_unhelpful_call_dropped():
    text = "The result of 6*7 is unknown."
    res = annotate_example(MockToolformerLLM(), text, "99", tools())
    assert res["kept_calls"] == []
    assert res["annotated"] == text


def test_search_call_kept():
    res = annotate_example(MockToolformerLLM(),
                           "The capital of France is unknown.", "Paris", tools())
    assert "search(capital of france)" in res["annotated"]
    assert "Paris" in res["annotated"]


def test_unknown_tool_skipped():
    res = annotate_example(MockToolformerLLM(), "The result of 6*7 is unknown.", "42", {})
    assert res["kept_calls"] == []
