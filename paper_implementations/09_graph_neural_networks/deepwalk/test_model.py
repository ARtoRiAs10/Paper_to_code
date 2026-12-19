import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from model import (random_walk, generate_walks, cooccurrence_matrix,
                   pmi_matrix, deepwalk_embeddings, cosine_similarity)


def two_cliques(n=4):
    adj = np.zeros((2 * n, 2 * n))
    for i in range(n):
        for j in range(n):
            if i != j:
                adj[i, j] = 1; adj[i + n, j + n] = 1
    return adj


def test_random_walk_valid_and_length():
    adj = two_cliques(4)
    rng = np.random.default_rng(0)
    w = random_walk(adj, 0, 64, rng)
    assert len(w) == 64
    for a, b in zip(w[:-1], w[1:]):
        assert adj[a, b] == 1
        assert (a < 4) == (b < 4)  # stays inside its clique


def test_generate_walks_deterministic():
    adj = two_cliques(4)
    a = generate_walks(adj, 2, 6, seed=0)
    b = generate_walks(adj, 2, 6, seed=0)
    assert a == b
    assert len(a) == 8 * 2


def test_cooccurrence_symmetry_and_window():
    walks = [[0, 1, 2]]
    counts = cooccurrence_matrix(walks, 3, window=1)
    assert counts[0, 1] == 1 and counts[1, 0] == 1
    assert counts[1, 2] == 1
    assert counts[0, 2] == 0  # outside window


def test_pmi_nonnegative_and_finite():
    counts = np.array([[0., 3., 1.], [3., 0., 2.], [1., 2., 0.]])
    m = pmi_matrix(counts)
    assert np.isfinite(m).all()
    assert (m >= 0).all()


def test_embeddings_shape_and_deterministic():
    adj = two_cliques(4)
    e1 = deepwalk_embeddings(adj, dim=4, num_walks=4, walk_length=8, seed=0)
    e2 = deepwalk_embeddings(adj, dim=4, num_walks=4, walk_length=8, seed=0)
    assert e1.shape == (8, 4)
    assert np.allclose(e1, e2)


def test_community_structure_preserved():
    adj = two_cliques(4)
    emb = deepwalk_embeddings(adj, dim=4, num_walks=8, walk_length=10, seed=0)
    sim = cosine_similarity(emb, emb)
    within = np.mean([sim[i, j] for i in range(4) for j in range(4) if i != j])
    across = np.mean([sim[i, j] for i in range(4) for j in range(4, 8)])
    assert within > across
