"""Randomized smoothing + ℓ2 certification (Cohen et al. 2019)."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
from statistics import NormalDist

_STD_NORMAL = NormalDist()


@torch.no_grad()
def smooth_predict(model: nn.Module, x: torch.Tensor, n_samples: int = 100,
                   sigma: float = 0.25, seed: int = 0) -> dict:
    """Majority vote over Gaussian-perturbed copies of x (B, ...)."""
    model.eval()
    B = x.size(0)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    noise = torch.randn((n_samples, *x.shape), generator=gen, device=x.device) * sigma
    x_noisy = (x.unsqueeze(0) + noise).reshape(n_samples * B, *x.shape[1:])
    logits = model(x_noisy).reshape(n_samples, B, -1)
    counts = logits.argmax(dim=-1).float().mean(dim=0)  # (B,)
    # fraction per class
    classes = logits.argmax(dim=-1)  # (n_samples, B)
    num_classes = logits.size(-1)
    probs = torch.zeros(B, num_classes, device=x.device)
    for c in range(num_classes):
        probs[:, c] = (classes == c).float().mean(dim=0)
    predicted = probs.argmax(dim=-1)
    p_a = probs.gather(1, predicted.unsqueeze(1)).squeeze(1)
    return {"predicted": predicted, "p_a": p_a, "probs": probs}


def certified_radius(p_a: float, sigma: float) -> float:
    """Cohen et al. ℓ2 radius: sigma * Phi^{-1}(p_A) when p_A > 0.5, else 0."""
    if p_a <= 0.5:
        return 0.0
    p_a = min(float(p_a), 1.0 - 1e-12)  # inv_cdf(1.0) is infinite
    return float(sigma * _STD_NORMAL.inv_cdf(p_a))


def robust_radius_from_counts(counts_top: int, n_samples: int, sigma: float,
                              alpha: float = 0.05) -> float:
    """Conservative certificate using a binomial lower confidence bound."""
    if n_samples <= 0:
        return 0.0
    p_hat = counts_top / n_samples
    # Wilson-style / normal lower bound (simple, deterministic)
    z = _STD_NORMAL.inv_cdf(1 - alpha)
    denom = 1 + z ** 2 / n_samples
    centre = p_hat + z ** 2 / (2 * n_samples)
    margin = z * math.sqrt((p_hat * (1 - p_hat) + z ** 2 / (4 * n_samples)) / n_samples)
    p_lower = (centre - margin) / denom
    if p_lower <= 0.5:
        return 0.0
    return float(sigma * _STD_NORMAL.inv_cdf(p_lower))


def certify(model: nn.Module, x: torch.Tensor, n_samples: int = 100,
            sigma: float = 0.25, seed: int = 0) -> dict:
    res = smooth_predict(model, x, n_samples=n_samples, sigma=sigma, seed=seed)
    radii = [certified_radius(float(p), sigma) for p in res["p_a"]]
    return {"predicted": res["predicted"].tolist(), "p_a": res["p_a"].tolist(),
            "radius": radii}


if __name__ == "__main__":
    model = nn.Linear(4, 3)
    out = certify(model, torch.randn(2, 4), n_samples=50, seed=0)
    print("certified:", out)
