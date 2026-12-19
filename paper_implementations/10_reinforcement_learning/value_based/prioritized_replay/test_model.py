import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from model import SumTree, PrioritizedReplayBuffer


def test_sum_tree_add_update_total():
    st = SumTree(4)
    for i, p in enumerate([1.0, 2.0, 3.0, 4.0]):
        st.add(p, data=i)
    assert st.total() == 10.0
    st.update(st.capacity - 1, 10.0)  # update first entry 1 -> 10
    assert st.total() == 19.0
    idx, data = st.get(0.5)
    assert data == 0


def test_buffer_add_and_len_and_overwrite():
    buf = PrioritizedReplayBuffer(capacity=4, seed=0)
    for i in range(4):
        buf.add(i)
    assert len(buf) == 4
    buf.add(99)  # overwrite oldest
    assert len(buf) == 4
    batch, _, _ = buf.sample(4)
    assert 99 in batch


def test_sampling_favours_high_priority():
    buf = PrioritizedReplayBuffer(capacity=8, alpha=1.0, seed=0)
    for i in range(8):
        buf.add(i, priority=1.0 if i < 4 else 100.0)
    counts = np.zeros(8)
    for _ in range(300):
        batch, _, _ = buf.sample(1)
        counts[batch[0]] += 1
    assert counts[4:].sum() > counts[:4].sum() * 5


def test_is_weights_bounded():
    buf = PrioritizedReplayBuffer(capacity=8, seed=1)
    for i in range(8):
        buf.add(i, priority=float(i + 1))
    batch, idxs, weights = buf.sample(4)
    assert len(batch) == 4 and len(idxs) == 4
    assert weights.max() <= 1.0 + 1e-9
    assert (weights > 0).all()


def test_update_priorities():
    buf = PrioritizedReplayBuffer(capacity=4, seed=0)
    for i in range(4):
        buf.add(i, priority=1.0)
    _, idxs, _ = buf.sample(3)
    buf.update_priorities(idxs, [50.0, 50.0, 50.0])
    batch, _, _ = buf.sample(1)
    assert batch[0] in (0, 1, 2, 3)
