"""Tree-of-Thoughts beam search (Yao et al. 2023)."""
from __future__ import annotations
from typing import Callable, Dict, List, Tuple


def grid_neighbors(state: Tuple[int, int], size: int = 5) -> List[Tuple[int, int]]:
    x, y = state
    cand = [(x + 1, y), (x, y + 1), (x - 1, y), (x, y - 1)]
    return [(a, b) for a, b in cand if 0 <= a < size and 0 <= b < size]


def manhattan(state: Tuple[int, int], goal: Tuple[int, int]) -> float:
    return -(abs(state[0] - goal[0]) + abs(state[1] - goal[1]))


def beam_search(start, goal, propose_fn: Callable[[object], List],
                score_fn: Callable[[object, object], float],
                beam_width: int = 2, max_depth: int = 6) -> Dict:
    beam: List[List] = [[start]]
    best_path = [start]
    nodes_expanded = 0
    for depth in range(max_depth):
        candidates = []
        seen = set()
        for path in beam:
            for nxt in propose_fn(path[-1]):
                nodes_expanded += 1
                if nxt in seen:
                    continue
                seen.add(nxt)
                cand_path = path + [nxt]
                if nxt == goal:
                    return {"path": cand_path, "nodes_expanded": nodes_expanded,
                            "success": True, "depth": depth + 1}
                candidates.append((score_fn(nxt, goal), cand_path))
        if not candidates:
            break
        candidates.sort(key=lambda t: (-t[0], t[1]))
        beam = [p for _, p in candidates[:beam_width]]
        best_path = beam[0]
    return {"path": best_path, "nodes_expanded": nodes_expanded,
            "success": bool(best_path) and best_path[-1] == goal,
            "depth": len(best_path) - 1}


class MockToTLLM:
    def __init__(self, size: int = 5):
        self.size = size

    def propose_thoughts(self, state):
        return grid_neighbors(state, self.size)

    def score_thought(self, state, goal):
        return manhattan(state, goal)


def tot_search(llm, start, goal, beam_width: int = 2, max_depth: int = 6) -> Dict:
    return beam_search(start, goal, llm.propose_thoughts, llm.score_thought,
                       beam_width=beam_width, max_depth=max_depth)


if __name__ == "__main__":
    res = tot_search(MockToTLLM(), (0, 0), (2, 2), beam_width=2, max_depth=4)
    print(res["path"], "nodes:", res["nodes_expanded"])
