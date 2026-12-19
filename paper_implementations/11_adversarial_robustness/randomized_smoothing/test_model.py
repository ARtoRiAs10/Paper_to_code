import sys
import math
from pathlib import Path
import torch
import torch.nn as nn
from statistics import NormalDist

sys.path.insert(0, str(Path(__file__).parent))
from model import (smooth_predict, certified_radius, robust_radius_from_counts, certify)


def test_certified_radius_formula():
    sigma = 0.25
    p = 0.975
    expected = sigma * NormalDist().inv_cdf(p)
    assert abs(certified_radius(p, sigma) - expected) < 1e-5
    assert certified_radius(0.5, sigma) == 0.0
    assert certified_radius(0.49, sigma) == 0.0
    assert certified_radius(0.4, sigma) == 0.0


def test_radius_monotonic_in_confidence():
    r1 = certified_radius(0.7, 0.5)
    r2 = certified_radius(0.9, 0.5)
    r3 = certified_radius(0.99, 0.5)
    assert 0 < r1 < r2 < r3


def test_robust_radius_lower_bound_is_conservative():
    r = robust_radius_from_counts(95, 100, sigma=0.5, alpha=0.05)
    r_resample = certified_radius(0.95, 0.5)
    assert r > 0
    assert r < r_resample  # confidence bound is strictly conservative
    assert robust_radius_from_counts(50, 100, sigma=0.5) == 0.0


def test_smooth_predict_constant_classifier():
    class Const(nn.Module):
        def forward(self, x):
            return torch.tensor([[0.0, 5.0, 0.0]]).expand(x.size(0), -1)
    res = smooth_predict(Const(), torch.randn(2, 4), n_samples=20, sigma=0.1, seed=0)
    assert res["predicted"].tolist() == [1, 1]
    assert torch.allclose(res["p_a"], torch.ones(2))
    assert torch.allclose(res["probs"].sum(dim=-1), torch.ones(2))


def test_smooth_predict_deterministic_with_seed():
    torch.manual_seed(0)
    model = nn.Linear(4, 3)
    x = torch.randn(2, 4)
    a = smooth_predict(model, x, n_samples=20, seed=1)
    b = smooth_predict(model, x, n_samples=20, seed=1)
    assert torch.equal(a["predicted"], b["predicted"])
    assert torch.allclose(a["probs"], b["probs"])


def test_certify_shapes_and_radius():
    class Const(nn.Module):
        def forward(self, x):
            return torch.tensor([[5.0, 0.0]]).expand(x.size(0), -1)
    out = certify(Const(), torch.randn(2, 4), n_samples=20, sigma=0.25, seed=0)
    assert out["predicted"] == [0, 0]
    assert all(r > 0 for r in out["radius"])
