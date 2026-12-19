import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from model import grid_neighbors, manhattan, beam_search, MockToTLLM, tot_search


def test_grid_and_manhattan():
    assert grid_neighbors((0, 0), 5) == [(1, 0), (0, 1)]
    assert manhattan((0, 0), (2, 2)) == -4


def test_beam_finds_shortest_path():
    res = beam_search((0, 0), (2, 2), lambda s: grid_neighbors(s, 5),
                      manhattan, beam_width=2, max_depth=4)
    assert res["success"] and res["path"][-1] == (2, 2)
    assert len(res["path"]) - 1 == 4
    assert res["nodes_expanded"] > 0


def test_beam_width_one():
    res = beam_search((0, 0), (2, 2), lambda s: grid_neighbors(s, 5),
                      manhattan, beam_width=1, max_depth=4)
    assert res["success"] and res["path"][-1] == (2, 2)


def test_max_depth_limits():
    res = beam_search((0, 0), (2, 2), lambda s: grid_neighbors(s, 5),
                      manhattan, beam_width=2, max_depth=2)
    assert not res["success"]


def test_tot_search_with_llm():
    res = tot_search(MockToTLLM(), (0, 0), (3, 3), beam_width=3, max_depth=6)
    assert res["success"] and res["path"][-1] == (3, 3)
    assert len(res["path"]) - 1 == 6
