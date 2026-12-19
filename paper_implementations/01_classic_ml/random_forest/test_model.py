import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from decision_tree import DecisionTreeClassifier
from random_forest import RandomForestClassifier


def _data(seed=0, n=60):
    rng = np.random.default_rng(seed)
    X0 = rng.normal([-1.5, 0.0], 0.5, size=(n // 2, 2))
    X1 = rng.normal([1.5, 0.0], 0.5, size=(n // 2, 2))
    X = np.vstack([X0, X1])
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    return X, y


def test_decision_tree_fit_predict():
    X, y = _data()
    dt = DecisionTreeClassifier(max_depth=3, max_features=None)
    dt.fit(X, y)
    pred = dt.predict(X)
    assert pred.shape == y.shape
    assert (pred == y).mean() >= 0.85


def test_random_forest_fit_predict():
    X, y = _data()
    rf = RandomForestClassifier(n_estimators=5, max_depth=3, max_features=2)
    rf.fit(X, y)
    pred = rf.predict(X)
    assert pred.shape == y.shape
    assert (pred == y).mean() >= 0.85
    assert len(rf.trees) == 5
