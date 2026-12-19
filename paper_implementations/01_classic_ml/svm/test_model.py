import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))


def _SVMClassifier():
    pytest.importorskip("sklearn")
    from SVM import SVMClassifier
    return SVMClassifier


def test_svm_train_and_evaluate():
    SVMClassifier = _SVMClassifier()
    rng = np.random.default_rng(0)
    X0 = rng.normal([-2, -2], 0.5, size=(30, 2))
    X1 = rng.normal([2, 2], 0.5, size=(30, 2))
    X = np.vstack([X0, X1])
    y = np.array([0] * 30 + [1] * 30)
    clf = SVMClassifier(kernel="linear", C=1.0)
    Xtr, Xte, ytr, yte = clf.preprocess_data(X, y, test_size=0.25, random_state=0)
    assert Xtr.shape[1] == 2 and Xte.shape[1] == 2
    clf.train(Xtr, ytr)
    acc, report = clf.evaluate(Xte, yte)
    assert acc >= 0.9
    assert isinstance(report, str)
