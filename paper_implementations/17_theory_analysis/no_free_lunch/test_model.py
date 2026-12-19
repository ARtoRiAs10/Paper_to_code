import sys
from pathlib import Path
import numpy as np
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "data"))
sys.path.insert(0, str(HERE))
from generate_data import generate_dataset1, generate_dataset2


def test_dataset_shapes_and_binary_labels():
    for fn in (generate_dataset1, generate_dataset2):
        X, y = fn()
        assert X.shape == (100, 2)
        assert y.shape == (100,)
        assert set(np.unique(y).tolist()).issubset({0, 1})


def test_dataset1_is_linearly_separable():
    X, y = generate_dataset1()
    pred = (X[:, 0] + X[:, 1] > 0).astype(int)
    assert (pred == y).mean() == 1.0


def test_dataset2_is_xor_like():
    X, y = generate_dataset2()
    assert y.mean() > 0.2 and y.mean() < 0.8  # both classes present


def _algorithms():
    pytest.importorskip("sklearn")
    from algorithms.decision_tree import DecisionTree
    from algorithms.knn import KNN
    return DecisionTree, KNN


def test_algorithms_train_and_evaluate():
    DecisionTree, KNN = _algorithms()
    X, y = generate_dataset1()
    for cls in (DecisionTree, KNN):
        model = cls()
        model.train(X, y)
        acc = model.evaluate(X, y)
        assert 0.0 <= acc <= 1.0
        assert acc >= 0.5
