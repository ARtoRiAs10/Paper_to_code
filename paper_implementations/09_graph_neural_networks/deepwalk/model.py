"""DeepWalk (Perozzi et al. 2014): random walks + PMI/SVD node embeddings."""
from __future__ import annotations
import numpy as np


def random_walk(adj: np.ndarray, start: int, length: int, rng: np.random.Generator) -> list:
    walk = [int(start)]
    cur = int(start)
    for _ in range(length - 1):
        nbrs = np.flatnonzero(adj[cur])
        if len(nbrs) == 0:
            break
        cur = int(rng.choice(nbrs))
        walk.append(cur)
    return walk


def generate_walks(adj: np.ndarray, num_walks: int = 10, walk_length: int = 8,
                   seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    n = adj.shape[0]
    walks = []
    for node in range(n):
        for _ in range(num_walks):
            walks.append(random_walk(adj, node, walk_length, rng))
    return walks


def cooccurrence_matrix(walks: list, num_nodes: int, window: int = 2) -> np.ndarray:
    counts = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    for walk in walks:
        L = len(walk)
        for i, node in enumerate(walk):
            lo = max(0, i - window)
            hi = min(L, i + window + 1)
            for j in range(lo, hi):
                if i != j:
                    counts[node, walk[j]] += 1.0
    return counts


def pmi_matrix(counts: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Positive pointwise mutual information matrix."""
    total = counts.sum()
    if total == 0:
        return np.zeros_like(counts)
    row = counts.sum(axis=1, keepdims=True)
    col = counts.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.log((counts * total) / (row @ col + eps) + eps)
    m[~np.isfinite(m)] = 0.0
    return np.maximum(m, 0.0)


def deepwalk_embeddings(adj: np.ndarray, dim: int = 8, num_walks: int = 10,
                        walk_length: int = 8, window: int = 2, seed: int = 0) -> np.ndarray:
    """Random walks -> co-occurrence -> PPMI -> truncated SVD embeddings."""
    n = adj.shape[0]
    walks = generate_walks(adj, num_walks, walk_length, seed)
    counts = cooccurrence_matrix(walks, n, window)
    m = pmi_matrix(counts + counts.T)
    # SVD-based embedding (Levy & Goldberg equivalence)
    u, s, _ = np.linalg.svd(m, full_matrices=False)
    k = min(dim, u.shape[1])
    emb = u[:, :k] * np.sqrt(np.maximum(s[:k], 0.0))
    if k < dim:
        emb = np.pad(emb, ((0, 0), (0, dim - k)))
    return emb


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    an = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)
    bn = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-8)
    return an @ bn.T


if __name__ == "__main__":
    adj = (np.random.default_rng(0).random((10, 10)) > 0.7).astype(float)
    adj = np.maximum(adj, adj.T); np.fill_diagonal(adj, 0)
    print("DeepWalk embeddings:", deepwalk_embeddings(adj).shape)
