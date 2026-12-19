import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from model import LATSNode, uct_score, MockLATSLlm, lats_search


def test_uct_formula_and_unvisited_inf():
    assert uct_score(10, 1.0, 0) == float("inf")
    expected = 1.0 / 2 + 1.4 * (10 ** 0.5) / (2 ** 0.5) * 1.0
    # compute exact: c * sqrt(log(10)/2)
    expected = 0.5 + 1.4 * (__import__("math").log(10) / 2) ** 0.5
    assert abs(uct_score(10, 1.0, 2, c=1.4) - expected) < 1e-6


def test_lats_finds_goal():
    llm = MockLATSLlm(max_state=6)
    res = lats_search(llm, start=1, goal=5, num_iterations=50)
    assert res["success"] is True
    assert res["final_state"] == 5
    assert res["states"][0] == 1
    assert len(res["actions"]) == len(res["states"]) - 1


def test_lats_expands_nodes_and_tracks_visits():
    llm = MockLATSLlm(max_state=6)
    res = lats_search(llm, start=1, goal=5, num_iterations=20)
    assert res["nodes_expanded"] > 0
    assert res["root_visits"] == 20


def test_lats_deterministic():
    llm = MockLATSLlm(max_state=6)
    a = lats_search(llm, start=1, goal=5, num_iterations=30)
    b = lats_search(MockLATSLlm(max_state=6), start=1, goal=5, num_iterations=30)
    assert a == b


def test_mock_llm_actions_bounds():
    llm = MockLATSLlm(max_state=3)
    assert llm.propose_actions(0) == [1]
    assert llm.propose_actions(3) == [-1]
    assert llm.step(0, -1) == 0
    assert llm.evaluate(3, 3) == 1.0
