"""Tests for 02 ReAct."""
import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

impl = importlib.import_module(os.environ.get("EXERCISE_IMPL", "solution"))

from mock_llm import CalculatorTool, MockReActLLM, SearchTool


def tools():
    return {"calculator": CalculatorTool(), "search": SearchTool()}


def test_parse_action():
    assert impl.parse_action("Thought: x\nAction: calculator[2 + 2]") == ("calculator", "2 + 2")
    assert impl.parse_action("Action: search[capital of France]") == ("search", "capital of France")
    assert impl.parse_action("no action here") == (None, None)


def test_parse_final_answer():
    assert impl.parse_final_answer("blah\nFinal Answer: 42") == "42"
    assert impl.parse_final_answer("nothing") is None


def test_react_single_step_math():
    agent = impl.ReActAgent(MockReActLLM(), tools(), max_steps=5)
    res = agent.run("What is 12 * 3?")
    assert res["success"] is True
    assert res["answer"] == "36"
    assert res["steps"] == 2  # one tool step + final answer
    assert res["trajectory"][0]["action"] == "calculator"
    assert res["trajectory"][0]["observation"] == "36"


def test_react_multistep_math():
    agent = impl.ReActAgent(MockReActLLM(), tools(), max_steps=5)
    res = agent.run("What is 3 + 4 multiplied by 5?")
    assert res["success"] is True
    assert res["answer"] == "35"
    obs = [t["observation"] for t in res["trajectory"] if t["observation"] is not None]
    assert obs[:2] == ["7", "35"]


def test_react_search():
    agent = impl.ReActAgent(MockReActLLM(), tools(), max_steps=5)
    res = agent.run("What is the capital of France?")
    assert res["success"] is True
    assert res["answer"] == "Paris"
    assert res["trajectory"][0]["action"] == "search"


def test_react_max_steps_respected():
    agent = impl.ReActAgent(MockReActLLM(), tools(), max_steps=1)
    res = agent.run("What is 3 + 4 multiplied by 5?")
    assert res["success"] is False
    assert res["steps"] == 1
    assert res["answer"] is None


def test_react_unknown_tool_observation():
    agent = impl.ReActAgent(MockReActLLM(), {}, max_steps=3)
    res = agent.run("What is 12 * 3?")
    assert res["success"] is False
    assert "unknown tool" in res["trajectory"][0]["observation"]
