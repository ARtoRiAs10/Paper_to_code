"""Carlini & Wagner L2 attack (optimisation-based)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def cw_raw_margin(logits: torch.Tensor, y: torch.Tensor, confidence: float = 0.0) -> torch.Tensor:
    """Z_y - max_{j != y} Z_j + κ (positive = correct, <= 0 = adversarial)."""
    correct = logits.gather(1, y.unsqueeze(1)).squeeze(1)
    other = logits.clone()
    other.scatter_(1, y.unsqueeze(1), -float("inf"))
    other_max = other.max(dim=1).values
    return correct - other_max + confidence


def cw_margin(logits: torch.Tensor, y: torch.Tensor, confidence: float = 0.0) -> torch.Tensor:
    """f(x) = max(Z_y - max_{j != y} Z_j + κ, 0); minimising it drives misclassification."""
    return torch.clamp(cw_raw_margin(logits, y, confidence), min=0.0)


def cw_l2_objective(delta: torch.Tensor, margin: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """Objective: ||δ||_2^2 + c * max(margin, 0)."""
    return delta.flatten(1).pow(2).sum(dim=1) + c * margin


def cw_l2_attack(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                 steps: int = 100, lr: float = 0.01, c: float = 1.0,
                 confidence: float = 0.0) -> torch.Tensor:
    """Minimise ||δ||_2^2 + c * f(x + δ) with Adam over δ."""
    delta = torch.zeros_like(x, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    best = x.detach().clone()
    best_obj = float("inf")
    for _ in range(steps):
        opt.zero_grad()
        x_adv = x + delta
        logits = model(x_adv)
        margin = cw_margin(logits, y, confidence)
        obj = cw_l2_objective(delta, margin, c).mean()
        obj.backward()
        opt.step()
        with torch.no_grad():
            v = obj.item()
            if v < best_obj:
                best_obj = v
                best = (x + delta).detach().clone()
    return best


if __name__ == "__main__":
    model = nn.Linear(4, 3)
    x = torch.randn(2, 4)
    y = torch.randint(0, 3, (2,))
    print("C&W attack shape:", cw_l2_attack(model, x, y, steps=20).shape)
