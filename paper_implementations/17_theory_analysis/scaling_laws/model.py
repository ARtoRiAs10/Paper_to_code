"""Scaling laws: power-law fit and compute-optimal allocation (Kaplan 2020; Hoffmann 2022)."""
from __future__ import annotations
import numpy as np


def power_law_loss(params, a: float, alpha: float, eps: float = 0.0):
    """L(N) = a * N^(-alpha) + eps."""
    params = np.asarray(params, dtype=float)
    return a * np.power(params, -alpha) + eps


def fit_power_law(params, losses):
    """Fit log(L - eps) = log(a) - alpha * log(N) with eps=0 (linear regression)."""
    params = np.asarray(params, dtype=float)
    losses = np.asarray(losses, dtype=float)
    lx = np.log(params)
    ly = np.log(losses)
    alpha_neg, log_a = np.polyfit(lx, ly, 1)
    return {"a": float(np.exp(log_a)), "alpha": float(-alpha_neg)}


def compute_optimal_allocation(compute_budget: float, a_n: float, alpha_n: float,
                               a_d: float, alpha_d: float) -> dict:
    """Minimise L(N,D)=a_n N^-alpha_n + a_d D^-alpha_d subject to C = 6 N D.

    Solution: N* ∝ C^{alpha_d/(alpha_n+alpha_d)},
              D* ∝ C^{alpha_n/(alpha_n+alpha_d)}.
    Returns the full allocation dict with loss estimate.
    """
    denom = alpha_n + alpha_d
    # Lagrange solution to N^alpha... derive with N = C/(6D)
    # d/dN: -a_n alpha_n N^{-alpha_n-1} - a_d alpha_d D^{-alpha_d-1} dD/dN = 0
    # with D = C/(6N) => dD/dN = -D/N
    # => a_n alpha_n N^{-alpha_n-1} = a_d alpha_d D^{-alpha_d-1} * D/N
    # => a_n alpha_n N^{-alpha_n} = a_d alpha_d D^{-alpha_d}
    # => (D/N)^... solve numerically in log-space for clarity:
    # N* = (a_n alpha_n / (a_d alpha_d))^{1/(alpha_n+alpha_d)} * D^{...}
    # Use closed-form with C=6ND:
    k = alpha_n / denom
    ratio = (a_d * alpha_d / (a_n * alpha_n)) ** (1.0 / denom)
    N = (compute_budget / 6.0) ** (alpha_d / denom) * (ratio ** (alpha_d / denom)) * 1.0
    # simpler: derive exact closed form:
    # N* = [ (a_n alpha_n)/(a_d alpha_d) ]^{1/(alpha_n+alpha_d)} * D^{(alpha_d+1)/(alpha_n+alpha_d)}
    # Let's solve directly in log space for robustness:
    from math import log, exp
    # from a_n alpha_n N^{-alpha_n} = a_d alpha_d D^{-alpha_d}, D=C/(6N):
    # a_n alpha_n N^{-alpha_n} = a_d alpha_d (C/6)^{-alpha_d} N^{alpha_d}
    # N^{alpha_n+alpha_d} = (a_n alpha_n)/(a_d alpha_d) * (C/6)^{alpha_d}
    N_opt = exp(
        (log(a_n * alpha_n) - log(a_d * alpha_d) + alpha_d * log(compute_budget / 6.0))
        / denom
    )
    D_opt = compute_budget / (6.0 * N_opt)
    loss = float(power_law_loss(N_opt, a_n, alpha_n) + power_law_loss(D_opt, a_d, alpha_d))
    return {"N_opt": float(N_opt), "D_opt": float(D_opt),
            "tokens_per_param": float(D_opt / N_opt), "loss": loss,
            "compute": float(compute_budget)}


if __name__ == "__main__":
    print(compute_optimal_allocation(1e20, a_n=406.4, alpha_n=0.34, a_d=410.7, alpha_d=0.28))
