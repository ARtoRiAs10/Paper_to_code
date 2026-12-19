import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from perceptron import Perceptron


def test_perceptron_learns_linearly_separable():
    rng = np.random.default_rng(0)
    X0 = rng.normal([-1, -1], 0.3, size=(20, 2))
    X1 = rng.normal([1, 1], 0.3, size=(20, 2))
    X = np.vstack([X0, X1])
    y = np.array([0] * 20 + [1] * 20)
    p = Perceptron(learning_rate=0.1, n_epochs=50, random_state=0)
    p.fit(X, y)
    pred = p.predict(X)
    assert pred.shape == y.shape
    assert (pred == y).mean() >= 0.95


def test_perceptron_losses_recorded():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(10, 2))
    y = (X[:, 0] > 0).astype(int)
    p = Perceptron(n_epochs=5)
    p.fit(X, y)
    assert len(p.losses) == 5
    assert all(0.0 <= l <= 1.0 for l in p.losses)
