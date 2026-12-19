"""Fast Gradient Sign Method (Goodfellow et al. 2014)."""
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


def fgsm_attack(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                eps: float, clamp_min=None, clamp_max=None) -> torch.Tensor:
    """x_adv = x + eps * sign(grad_x CE(model(x), y))."""
    x_adv = x.detach().clone().requires_grad_(True)
    logits = model(x_adv)
    loss = F.cross_entropy(logits, y)
    grad = torch.autograd.grad(loss, x_adv)[0]
    x_adv = x_adv.detach() + eps * grad.sign()
    if clamp_min is not None or clamp_max is not None:
        x_adv = torch.clamp(x_adv, clamp_min, clamp_max)
    return x_adv.detach()


def adversarial_training_step(model, x, y, optimizer, eps=0.1):
    x_adv = fgsm_attack(model, x, y, eps)
    optimizer.zero_grad()
    loss = F.cross_entropy(model(x_adv), y)
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def accuracy(model, x, y):
    return (model(x).argmax(-1) == y).float().mean().item()


def build_model(config: Config = None) -> SmallCNN:
    if config is None:
        config = get_config("smoke")
    return SmallCNN(in_channels=config.model_kwargs.get("in_channels", 3),
                    num_classes=config.model_kwargs.get("num_classes", 4))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    x = torch.randn(4, 3, 16, 16)
    y = torch.randint(0, 4, (4,))
    print("clean loss:", F.cross_entropy(m(x), y).item(),
          "adv loss:", F.cross_entropy(m(fgsm_attack(m, x, y, 0.1)), y).item())
