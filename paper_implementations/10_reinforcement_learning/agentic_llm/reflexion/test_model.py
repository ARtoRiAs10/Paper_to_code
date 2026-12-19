import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from model import NumberGuessEnv, MockReflexiveLLM, run_reflexion, run_no_reflection


def test_env_feedback():
    env = NumberGuessEnv(4)
    assert env.step(1) == ("too low (guess higher)", False)
    assert env.step(5) == ("too high (guess lower)", False)
    assert env.step(4) == ("correct", True)


def test_reflexion_succeeds():
    res = run_reflexion(NumberGuessEnv(4), MockReflexiveLLM(1, 5), max_trials=4)
    assert res["success"] and res["num_trials"] <= 4
    assert res["trials"][0]["guess"] == 1
    assert res["trials"][-1]["guess"] == 4
    assert len(res["reflections"]) == res["num_trials"] - 1


def test_memory_grows():
    res = run_reflexion(NumberGuessEnv(5), MockReflexiveLLM(1, 5), max_trials=5)
    assert res["success"]
    assert all("guess" in r.lower() for r in res["reflections"])


def test_no_reflection_baseline_fails():
    res = run_no_reflection(NumberGuessEnv(4), MockReflexiveLLM(1, 5), max_trials=4)
    assert not res["success"]
    assert all(t["guess"] == 1 for t in res["trials"])


def test_max_trials_enforced():
    res = run_reflexion(NumberGuessEnv(4), MockReflexiveLLM(1, 5), max_trials=1)
    assert not res["success"] and res["num_trials"] == 1
