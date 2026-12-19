"""Prioritized Experience Replay with a sum tree (Schaul et al. 2016)."""
from __future__ import annotations
import numpy as np


class SumTree:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.data = [None] * capacity
        self.n_entries = 0
        self.write = 0

    def _propagate(self, idx: int, delta: float):
        parent = (idx - 1) // 2
        self.tree[parent] += delta
        if parent != 0:
            self._propagate(parent, delta)

    def update(self, idx: int, priority: float):
        delta = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, delta)

    def add(self, priority: float, data):
        idx = self.write + self.capacity - 1
        self.data[self.write] = data
        self.update(idx, priority)
        self.write = (self.write + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)
        return idx

    def total(self) -> float:
        return float(self.tree[0])

    def get(self, value: float):
        """Find leaf index and data for cumulative value in [0, total)."""
        idx = 0
        while idx < self.capacity - 1:
            left = 2 * idx + 1
            if value <= self.tree[left]:
                idx = left
            else:
                value -= self.tree[left]
                idx = left + 1
        data_idx = idx - self.capacity + 1
        return idx, self.data[data_idx]


class PrioritizedReplayBuffer:
    def __init__(self, capacity: int = 64, alpha: float = 0.6, beta: float = 0.4,
                 eps: float = 1e-5, seed: int = 0):
        self.tree = SumTree(capacity)
        self.alpha = alpha
        self.beta = beta
        self.eps = eps
        self.max_priority = 1.0
        self.rng = np.random.default_rng(seed)

    def add(self, data, priority: float = None):
        if priority is None:
            priority = self.max_priority
        p = (abs(priority) + self.eps) ** self.alpha
        self.max_priority = max(self.max_priority, abs(priority) + self.eps)
        return self.tree.add(p, data)

    def __len__(self):
        return self.tree.n_entries

    def sample(self, batch_size: int):
        total = self.tree.total()
        batch = []
        indices = []
        weights = []
        segment = total / batch_size
        for i in range(batch_size):
            a, b = segment * i, segment * (i + 1)
            value = self.rng.uniform(a, b)
            idx, data = self.tree.get(min(value, total - 1e-9))
            p = self.tree.tree[idx] / max(total, 1e-12)
            w = (self.tree.n_entries * p) ** (-self.beta)
            batch.append(data)
            indices.append(idx)
            weights.append(w)
        weights = np.array(weights, dtype=np.float64)
        weights = weights / weights.max()
        return batch, indices, weights

    def update_priorities(self, indices, priorities):
        for idx, pr in zip(indices, priorities):
            p = (abs(pr) + self.eps) ** self.alpha
            self.max_priority = max(self.max_priority, abs(pr) + self.eps)
            self.tree.update(idx, p)


if __name__ == "__main__":
    buf = PrioritizedReplayBuffer(capacity=8)
    for i in range(6):
        buf.add((i, i), priority=float(i + 1))
    batch, idxs, weights = buf.sample(3)
    print("PER sampled:", batch, "weights:", weights)
