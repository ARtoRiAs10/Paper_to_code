"""Tests for 03 Tree-of-Thoughts."""
import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

impl = importlib.import_module(os.environ.get("EXERCISE_IMPL", "solution"))


def propose(state):
    return impl.grid_neighbors(state, size=5)


def score(state, goal):
    return impl.manhattan(state, goal)


class MockToTLLM:
    def propose_thoughts(self, state):
        return impl.grid_neighbors(state, size=5)

    def score_thought(self, state, goal):
        return impl.manhattan(state, goal)


def test_neighbors_and_manhattan():
    assert impl.grid_neighbors((0, 0), 5) == [(1, 0), (0, 1)]
    assert impl.manhattan((0, 0), (2, 2)) == -4


def test_beam_finds_shortest_path():
    res = impl.beam_search((0, 0), (2, 2), propose, score,
                           beam_width=2, max_depth=4)
    assert res["success"] is True
    assert res["path"][0] == (0, 0)
    assert res["path"][-1] == (2, 2)
    assert len(res["path"]) - 1 == 4  # Manhattan distance
    assert res["depth"] == 4


def test_beam_expands_nodes():
    res = impl.beam_search((0, 0), (2, 2), propose, score,
                           beam_width=2, max_depth=4)
    assert res["nodes_expanded"] > 0


def test_beam_width_one_is_greedy():
    res = impl.beam_search((0, 0), (2, 2), propose, score,
                           beam_width=1, max_depth=4)
    assert res["success"] is True
    assert res["path"][-1] == (2, 2)


def test_beam_max_depth_limits():
    res = impl.beam_search((0, 0), (2, 2), propose, score,
                           beam_width=2, max_depth=2)
    assert res["success"] is False
    assert len(res["path"]) - 1 == 2


def test_tot_search_with_llm():
    res = impl.tot_search(MockToTLLM(), (0, 0), (3, 3),
                          beam_width=3, max_depth=6)
    assert res["success"] is True
    assert res["path"][-1] == (3, 3)
    assert len(res["path"]) - 1 == 6
