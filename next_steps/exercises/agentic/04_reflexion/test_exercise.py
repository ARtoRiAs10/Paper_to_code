"""Tests for 04 Reflexion."""
import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

impl = importlib.import_module(os.environ.get("EXERCISE_IMPL", "solution"))

from mock_llm import MockReflexiveLLM


def make_env(secret=4):
    return impl.NumberGuessEnv(secret=secret, low=1, high=5)


def test_environment_feedback():
    env = make_env(4)
    assert env.step(1) == ("too low (guess higher)", False)
    assert env.step(5) == ("too high (guess lower)", False)
    assert env.step(4) == ("correct", True)


def test_reflexion_succeeds_within_trials():
    env = make_env(4)
    llm = MockReflexiveLLM(low=1, high=5)
    res = impl.run_reflexion(env, llm, max_trials=4)
    assert res["success"] is True
    assert res["num_trials"] <= 4
    guesses = [t["guess"] for t in res["trials"]]
    assert guesses[0] == 1
    assert guesses[-1] == 4
    assert len(res["reflections"]) == res["num_trials"] - 1


def test_reflection_memory_grows():
    env = make_env(5)
    llm = MockReflexiveLLM(low=1, high=5)
    res = impl.run_reflexion(env, llm, max_trials=5)
    assert res["success"] is True
    assert all("guess" in r.lower() for r in res["reflections"])


def test_no_reflection_baseline_fails():
    env = make_env(4)
    llm = MockReflexiveLLM(low=1, high=5)
    res = impl.run_no_reflection(env, llm, max_trials=4)
    assert res["success"] is False
    assert all(t["guess"] == 1 for t in res["trials"])


def test_max_trials_enforced_when_impossible():
    env = make_env(4)
    llm = MockReflexiveLLM(low=1, high=5)
    res = impl.run_reflexion(env, llm, max_trials=1)
    assert res["success"] is False
    assert res["num_trials"] == 1
