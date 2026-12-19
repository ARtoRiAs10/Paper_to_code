import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from model import (ReActAgent, MockReActLLM, CalculatorTool, SearchTool,
                   parse_action, parse_final_answer, safe_eval)


def tools():
    return {"calculator": CalculatorTool(), "search": SearchTool()}


def test_parse_action_and_final():
    assert parse_action("Action: calculator[2 + 2]") == ("calculator", "2 + 2")
    assert parse_action("none") == (None, None)
    assert parse_final_answer("Final Answer: 42") == "42"


def test_calculator_tool():
    assert CalculatorTool()("3 + 4") == 7
    assert SearchTool()("capital of France") == "Paris"


def test_single_step_math():
    res = ReActAgent(MockReActLLM(), tools(), max_steps=5).run("What is 12 * 3?")
    assert res["success"] and res["answer"] == "36"
    assert res["steps"] == 2


def test_multistep_math():
    res = ReActAgent(MockReActLLM(), tools(), max_steps=5).run("What is 3 + 4 multiplied by 5?")
    assert res["success"] and res["answer"] == "35"


def test_search_question():
    res = ReActAgent(MockReActLLM(), tools()).run("What is the capital of France?")
    assert res["success"] and res["answer"] == "Paris"


def test_max_steps_and_unknown_tool():
    res = ReActAgent(MockReActLLM(), tools(), max_steps=1).run("What is 3 + 4 multiplied by 5?")
    assert not res["success"] and res["steps"] == 1
    res2 = ReActAgent(MockReActLLM(), {}, max_steps=2).run("What is 12 * 3?")
    assert not res2["success"]
    assert "unknown tool" in res2["trajectory"][0]["observation"]
