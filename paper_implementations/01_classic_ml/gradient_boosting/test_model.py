import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from GBM import RegressionStump, GradientBoostingRegressor


def test_stump_fits_step_function():
    X = np.arange(10, dtype=float).reshape(-1, 1)
    y = np.where(X[:, 0] < 5, 1.0, 5.0)
    stump = RegressionStump()
    stump.fit(X, y)
    pred = stump.predict(X)
    assert pred.shape == y.shape
    assert np.mean((pred - y) ** 2) < 1.0


def test_gradient_boosting_reduces_mse():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, size=(80, 2))
    y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.1 * rng.normal(size=80)
    gb = GradientBoostingRegressor(n_estimators=30, learning_rate=0.1)
    baseline_mse = np.mean((y - y.mean()) ** 2)
    gb.fit(X, y)
    pred = gb.predict(X)
    mse = np.mean((pred - y) ** 2)
    assert pred.shape == y.shape
    assert mse < baseline_mse * 0.6
    assert len(gb.trees) == 30
