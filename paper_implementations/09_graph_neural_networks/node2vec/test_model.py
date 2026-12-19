import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from model import transition_probs, node2vec_walk, generate_walks


def path_graph():
    # 0-1-2-3-4
    adj = np.zeros((5, 5))
    for i in range(4):
        adj[i, i + 1] = adj[i + 1, i] = 1
    return adj


def test_transition_probs_sum_to_one():
    adj = path_graph()
    probs = transition_probs(adj, prev=0, cur=1, p=1.0, q=1.0)
    assert abs(probs.sum() - 1.0) < 1e-6
    assert probs[2] > 0 and probs[0] > 0


def test_pq_weights_correct():
    # triangle 0-1-2
    adj = np.ones((3, 3)) - np.eye(3)
    probs = transition_probs(adj, prev=0, cur=1, p=2.0, q=0.5)
    # from 1: neighbour 0 == prev -> 1/p = 0.5; neighbour 2 adjacent to prev -> 1
    assert abs(probs[0] / probs[2] - 0.5) < 1e-6


def test_pq_weights_distance_two():
    adj = path_graph()
    # prev=0, cur=1: neighbour 2 is distance 2 from prev -> 1/q
    probs = transition_probs(adj, prev=0, cur=1, p=1.0, q=2.0)
    # weights: 0 -> 1/p=1, 2 -> 1/q=0.5
    assert abs(probs[0] / probs[2] - 2.0) < 1e-6


def test_p_high_reduces_return():
    adj = path_graph()
    probs_low_p = transition_probs(adj, prev=0, cur=1, p=0.5, q=1.0)
    probs_high_p = transition_probs(adj, prev=0, cur=1, p=5.0, q=1.0)
    assert probs_high_p[0] < probs_low_p[0]  # return prob lower when p high


def test_walk_valid_and_deterministic():
    adj = path_graph()
    w1 = node2vec_walk(adj, 0, 10, 1.0, 1.0, np.random.default_rng(0))
    w2 = node2vec_walk(adj, 0, 10, 1.0, 1.0, np.random.default_rng(0))
    assert w1 == w2
    assert len(w1) == 10
    for a, b in zip(w1[:-1], w1[1:]):
        assert adj[a, b] == 1


def test_generate_walks_count_and_determinism():
    adj = path_graph()
    a = generate_walks(adj, num_walks=2, walk_length=5, p=1.0, q=1.0, seed=1)
    b = generate_walks(adj, num_walks=2, walk_length=5, p=1.0, q=1.0, seed=1)
    assert a == b
    assert len(a) == 5 * 2
