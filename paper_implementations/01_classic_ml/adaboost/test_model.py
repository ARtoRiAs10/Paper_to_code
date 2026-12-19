import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))


def _AdaBoost():
    pytest.importorskip("sklearn")
    from ada_boost import AdaBoost
    return AdaBoost


def test_boost_fits_separable_data():
    AdaBoost = _AdaBoost()
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-2, 0.5, (20, 2)), rng.normal(2, 0.5, (20, 2))])
    y = np.array([-1] * 20 + [1] * 20)
    clf = AdaBoost(n_estimators=5)
    clf.fit(X, y)
    pred = clf.predict(X)
    assert pred.shape == (40,)
    assert (pred == y).mean() >= 0.9
    assert len(clf.estimators) == 5
