"""node2vec: biased second-order random walks (Grover & Leskovec 2016)."""
from __future__ import annotations
import numpy as np


def transition_weights(adj_row_prev: np.ndarray, adj_row_cur: np.ndarray, p: float, q: float) -> np.ndarray:
    """Unnormalised 1-step transition weights from `cur` given previous node.

    For neighbour x of cur:
      w = 1/p if x == prev (return)
      w = 1   if x adjacent to prev (distance 1)
      w = 1/q otherwise (distance 2)
    """
    n = adj_row_cur.shape[0]
    weights = np.ones(n, dtype=np.float64) / q
    neighbors = np.flatnonzero(adj_row_cur)
    dist1 = (adj_row_prev[:] > 0)
    for x in neighbors:
        if x == np.argmax(adj_row_prev) and False:
            pass
    weights = np.where(adj_row_cur > 0, weights, 0.0)
    # distance-1 neighbours of prev (excluding prev itself)
    adj_prev_mask = adj_row_prev > 0
    weights = np.where((adj_row_cur > 0) & adj_prev_mask, 1.0, weights)
    return weights


def transition_probs(adj: np.ndarray, prev: int, cur: int, p: float = 1.0, q: float = 1.0) -> np.ndarray:
    """Normalised transition probabilities for all nodes from `cur` given `prev`."""
    n = adj.shape[0]
    probs = np.zeros(n, dtype=np.float64)
    nbrs = np.flatnonzero(adj[cur])
    if len(nbrs) == 0:
        return probs
    for x in nbrs:
        if x == prev:
            w = 1.0 / p
        elif adj[prev, x] > 0:
            w = 1.0
        else:
            w = 1.0 / q
        probs[x] = w
    return probs / probs.sum()


def node2vec_walk(adj: np.ndarray, start: int, walk_length: int, p: float, q: float,
                  rng: np.random.Generator) -> list:
    n = adj.shape[0]
    walk = [int(start)]
    # first step: uniform over neighbours
    nbrs = np.flatnonzero(adj[start])
    if len(nbrs) == 0 or walk_length <= 1:
        return walk
    cur = int(rng.choice(nbrs))
    walk.append(cur)
    prev = int(start)
    for _ in range(walk_length - 2):
        probs = transition_probs(adj, prev, cur, p, q)
        if probs.sum() == 0:
            break
        nxt = int(rng.choice(n, p=probs))
        walk.append(nxt)
        prev, cur = cur, nxt
    return walk


def generate_walks(adj: np.ndarray, num_walks: int = 5, walk_length: int = 10,
                   p: float = 1.0, q: float = 1.0, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    walks = []
    for node in range(adj.shape[0]):
        for _ in range(num_walks):
            walks.append(node2vec_walk(adj, node, walk_length, p, q, rng))
    return walks


if __name__ == "__main__":
    adj = np.array([[0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 1], [0, 0, 1, 0]], dtype=float)
    print("walk:", node2vec_walk(adj, 0, 8, 1.0, 1.0, np.random.default_rng(0)))
