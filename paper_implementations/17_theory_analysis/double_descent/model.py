"""Double-descent curve on a synthetic regression problem (Belkin et al. 2019).

We sweep the number of random features p (model capacity) on n training points.
Test error rises sharply when p approaches n (the interpolation threshold) and
then decreases again in the over-parameterised regime (p > n).
"""
from __future__ import annotations
import numpy as np


def synthetic_data(n_samples: int = 20, d: int = 10, noise: float = 0.5, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, d))
    w_true = rng.normal(size=d)
    y = X @ w_true + noise * rng.standard_normal(n_samples)
    X_test = rng.normal(size=(500, d))
    y_test = X_test @ w_true + noise * rng.standard_normal(500)
    return X, y, X_test, y_test


def feature_map(X: np.ndarray, W: np.ndarray, p: int) -> np.ndarray:
    """Random tanh features: tanh(X W_p) / sqrt(p)."""
    return np.tanh(X @ W[:, :p]) / np.sqrt(p)


def ridge_fit(Z: np.ndarray, y: np.ndarray, lam: float = 1e-8) -> np.ndarray:
    """Least-squares / tiny-ridge solution."""
    p = Z.shape[1]
    return np.linalg.solve(Z.T @ Z + lam * np.eye(p), Z.T @ y)


def double_descent_curve(n_samples: int = 20, p_max: int = 80, step: int = 2,
                         noise: float = 0.5, seed: int = 0, d: int = 10) -> dict:
    """Sweep model capacity p -> (train_mse, test_mse)."""
    rng = np.random.default_rng(seed + 1)
    X, y, X_test, y_test = synthetic_data(n_samples, d, noise, seed)
    W = rng.normal(size=(d, p_max)) / np.sqrt(d)
    ps = list(range(1, p_max + 1, step))
    train_mse, test_mse = [], []
    for p in ps:
        Z = feature_map(X, W, p)
        Zt = feature_map(X_test, W, p)
        w = ridge_fit(Z, y, lam=1e-8)
        train_mse.append(float(np.mean((Z @ w - y) ** 2)))
        test_mse.append(float(np.mean((Zt @ w - y_test) ** 2)))
    return {
        "num_params": ps,
        "train_mse": train_mse,
        "test_mse": test_mse,
        "n_samples": n_samples,
        "interpolation_param": min(ps, key=lambda p: abs(p - n_samples)),
    }


def peak_and_overfit_regime(curve: dict) -> dict:
    test = np.array(curve["test_mse"])
    peak_idx = int(np.argmax(test))
    return {
        "peak_param": curve["num_params"][peak_idx],
        "peak_test_mse": float(test[peak_idx]),
        "final_test_mse": float(test[-1]),
        "double_descent": bool(test[-1] < test[peak_idx] * 0.5),
    }


if __name__ == "__main__":
    c = double_descent_curve()
    print("peak:", peak_and_overfit_regime(c))
