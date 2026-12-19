"""TRADES loss (Zhang et al. 2019)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def trades_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                beta: float = 1.0, eps: float = 0.1, step_size: float = 0.01,
                steps: int = 1) -> tuple:
    """L = CE(f(x), y) + beta * KL( p(y|x) || p(y|x_adv) ), x_adv maximises KL."""
    logits_clean = model(x)
    probs_clean = F.softmax(logits_clean.detach(), dim=-1)
    x_adv = x.detach().clone()
    for _ in range(steps):
        x_adv.requires_grad_(True)
        logits_adv = model(x_adv)
        kl = F.kl_div(F.log_softmax(logits_adv, dim=-1), probs_clean,
                      reduction="batchmean")
        grad = torch.autograd.grad(kl, x_adv)[0]
        x_adv = (x_adv.detach() + step_size * grad.sign())
        x_adv = torch.clamp(x_adv, x - eps, x + eps)
    logits_adv = model(x_adv)
    kl_final = F.kl_div(F.log_softmax(logits_adv, dim=-1), probs_clean,
                        reduction="batchmean")
    ce = F.cross_entropy(logits_clean, y)
    loss = ce + beta * kl_final
    return loss, {"ce": ce.detach().item(), "kl": kl_final.detach().item()}


def build_model(in_classes: int = 3, in_dim: int = 4):
    return nn.Sequential(nn.Linear(in_dim, 16), nn.ReLU(), nn.Linear(16, in_classes))


if __name__ == "__main__":
    torch.manual_seed(0)
    m = build_model()
    x = torch.randn(4, 4)
    y = torch.randint(0, 3, (4,))
    loss, stats = trades_loss(m, x, y)
    print("TRADES:", float(loss), stats)
