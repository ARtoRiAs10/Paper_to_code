import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from model import (synthetic_data, feature_map, ridge_fit,
                   double_descent_curve, peak_and_overfit_regime)


def test_synthetic_data_shapes():
    X, y, Xt, yt = synthetic_data(10, 5, seed=1)
    assert X.shape == (10, 5) and y.shape == (10,)
    assert Xt.shape == (500, 5) and yt.shape == (500,)


def test_feature_map_shape_and_scale():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4, 6))
    W = rng.normal(size=(6, 10))
    Z = feature_map(X, W, 5)
    assert Z.shape == (4, 5)
    assert np.abs(Z).max() <= 1.0 / np.sqrt(5) + 1e-6


def test_ridge_fit_linear_solution():
    Z = np.eye(4)
    y = np.array([1.0, 2.0, 3.0, 4.0])
    w = ridge_fit(Z, y, lam=0.0)
    assert np.allclose(w, y, atol=1e-6)


def test_double_descent_curve_structure():
    c = double_descent_curve(n_samples=20, p_max=60, seed=0)
    assert len(c["num_params"]) == len(c["train_mse"]) == len(c["test_mse"])
    assert all(np.isfinite(c["test_mse"]))
    assert c["interpolation_param"] in (19, 21)


def test_double_descent_peak_and_recovery():
    c = double_descent_curve(n_samples=20, p_max=80, seed=1)
    stats = peak_and_overfit_regime(c)
    assert stats["peak_test_mse"] > stats["final_test_mse"]
    assert stats["double_descent"] is True
    assert abs(stats["peak_param"] - 20) <= 4


def test_curve_deterministic():
    a = double_descent_curve(n_samples=20, p_max=40, seed=3)
    b = double_descent_curve(n_samples=20, p_max=40, seed=3)
    assert np.allclose(a["test_mse"], b["test_mse"])
