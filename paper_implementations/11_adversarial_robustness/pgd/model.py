"""Projected Gradient Descent attack + adversarial training (Madry et al. 2018)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class SmallCNN(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 4, image_size: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(2),
            nn.Flatten(), nn.Linear(16 * 4, 32), nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def pgd_attack(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
               eps: float = 0.1, alpha: float = 0.025, steps: int = 5,
               random_start: bool = False, restarts: int = 1) -> torch.Tensor:
    """L∞ PGD: iterative sign-gradient ascent with projection to eps-ball."""
    best_adv = None
    best_loss = -float("inf")
    for r in range(restarts):
        if random_start:
            delta = torch.empty_like(x).uniform_(-eps, eps)
        else:
            delta = torch.zeros_like(x)
        x_adv = (x + delta).clamp(0, 1)
        for _ in range(steps):
            x_adv = x_adv.detach().clone().requires_grad_(True)
            loss = F.cross_entropy(model(x_adv), y)
            grad = torch.autograd.grad(loss, x_adv)[0]
            x_adv = x_adv.detach() + alpha * grad.sign()
            delta = (x_adv - x).clamp(-eps, eps)
            x_adv = (x + delta).clamp(0, 1)
        with torch.no_grad():
            loss_val = F.cross_entropy(model(x_adv), y).item()
        if loss_val > best_loss:
            best_loss = loss_val
            best_adv = x_adv.detach()
    return best_adv


def adversarial_train_step(model, x, y, optimizer, eps=0.1, alpha=0.025, steps=5):
    x_adv = pgd_attack(model, x, y, eps=eps, alpha=alpha, steps=steps)
    optimizer.zero_grad()
    loss = F.cross_entropy(model(x_adv), y)
    loss.backward()
    optimizer.step()
    return loss.item()


def robust_accuracy(model, x, y, eps=0.1, alpha=0.025, steps=5):
    x_adv = pgd_attack(model, x, y, eps=eps, alpha=alpha, steps=steps)
    return (model(x_adv).argmax(-1) == y).float().mean().item()


def build_model(config: Config = None) -> SmallCNN:
    if config is None:
        config = get_config("smoke")
    return SmallCNN(in_channels=config.model_kwargs.get("in_channels", 3),
                    num_classes=config.model_kwargs.get("num_classes", 4))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    x = torch.rand(4, 3, 16, 16)
    y = torch.randint(0, 4, (4,))
    adv = pgd_attack(m, x, y, eps=0.1, alpha=0.025, steps=5)
    print("PGD perturbation:", (adv - x).abs().max().item())
