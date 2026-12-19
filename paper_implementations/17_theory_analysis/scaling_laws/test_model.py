import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from model import power_law_loss, fit_power_law, compute_optimal_allocation


def test_power_law_monotonic_decreasing():
    N = np.array([1e6, 1e7, 1e8, 1e9, 1e10])
    L = power_law_loss(N, a=400.0, alpha=0.34)
    assert np.all(np.diff(L) < 0)
    assert np.all(L > 0)


def test_fit_power_law_recovers_exponents():
    N = np.logspace(6, 10, 20)
    a, alpha = 500.0, 0.3
    y = power_law_loss(N, a, alpha)
    fit = fit_power_law(N, y)
    assert abs(fit["alpha"] - alpha) < 1e-6
    assert abs(np.log(fit["a"]) - np.log(a)) < 1e-6


def test_compute_optimal_allocation_constraint():
    res = compute_optimal_allocation(1e20, a_n=406.4, alpha_n=0.34,
                                     a_d=410.7, alpha_d=0.28)
    assert abs(res["N_opt"] * res["D_opt"] * 6.0 - 1e20) / 1e20 < 1e-6
    assert res["loss"] > 0


def test_more_compute_more_params_and_data():
    r1 = compute_optimal_allocation(1e18, 406.4, 0.34, 410.7, 0.28)
    r2 = compute_optimal_allocation(1e20, 406.4, 0.34, 410.7, 0.28)
    assert r2["N_opt"] > r1["N_opt"]
    assert r2["D_opt"] > r1["D_opt"]
    assert r2["loss"] < r1["loss"]


def test_chinchilla_ratio_reasonable():
    res = compute_optimal_allocation(1e20, 406.4, 0.34, 410.7, 0.28)
    # D/N should be in a reasonable token-per-parameter range (10-1000)
    assert 1.0 < res["tokens_per_param"] < 1000.0
