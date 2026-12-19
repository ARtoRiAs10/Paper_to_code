"""Reference solution — 03 Tree-of-Thoughts."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple


def grid_neighbors(state: Tuple[int, int], size: int = 5) -> List[Tuple[int, int]]:
    """Deterministic predecessor list for a 2-D grid (up, down, left, right)."""
    x, y = state
    cand = [(x + 1, y), (x, y + 1), (x - 1, y), (x, y - 1)]
    return [(a, b) for a, b in cand if 0 <= a < size and 0 <= b < size]


def manhattan(state: Tuple[int, int], goal: Tuple[int, int]) -> float:
    """Score usable by beam search: higher is better."""
    return -(abs(state[0] - goal[0]) + abs(state[1] - goal[1]))


def reconstruct_path(parent: Dict, state) -> List:
    path = [state]
    while parent.get(state) is not None:
        state = parent[state]
        path.append(state)
    return list(reversed(path))


def beam_search(
    start,
    goal,
    propose_fn: Callable[[object], List],
    score_fn: Callable[[object, object], float],
    beam_width: int = 2,
    max_depth: int = 6,
) -> Dict:
    """Tree-of-Thoughts beam search over thought states.

    Returns {'path', 'nodes_expanded', 'success', 'depth'}.
    """
    beam: List[List] = [[start]]
    best_path = [start]
    nodes_expanded = 0
    for depth in range(max_depth):
        candidates: List[Tuple[float, List]] = []
        seen = set()
        for path in beam:
            for nxt in propose_fn(path[-1]):
                nodes_expanded += 1
                if nxt in seen:
                    continue
                seen.add(nxt)
                cand_path = path + [nxt]
                candidates.append((score_fn(nxt, goal), cand_path))
        if not candidates:
            break
        # Goal check: prefer exact goal regardless of score
        for score, path in candidates:
            if path[-1] == goal:
                return {"path": path, "nodes_expanded": nodes_expanded,
                        "success": True, "depth": depth + 1}
        candidates.sort(key=lambda t: (-t[0], t[1]))
        beam = [p for _, p in candidates[:beam_width]]
        best_path = beam[0]
    success = bool(best_path) and best_path[-1] == goal
    return {"path": best_path, "nodes_expanded": nodes_expanded,
            "success": success, "depth": len(best_path) - 1}


def tot_search(llm, start, goal, beam_width: int = 2, max_depth: int = 6) -> Dict:
    """Wrap ``llm.propose_thoughts(state)`` in beam search."""
    return beam_search(
        start,
        goal,
        propose_fn=lambda state: llm.propose_thoughts(state),
        score_fn=llm.score_thought,
        beam_width=beam_width,
        max_depth=max_depth,
    )
