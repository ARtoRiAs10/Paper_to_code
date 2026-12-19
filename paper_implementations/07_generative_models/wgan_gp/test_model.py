import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import (Generator, Critic, gradient_penalty, critic_loss,
                   generator_loss, build_model)


def test_shapes():
    g = build_model(get_config("smoke"))
    c = Critic()
    fake = g(torch.randn(4, 32))
    assert fake.shape == (4, 1, 32, 32)
    assert c(fake).shape == (4, 1)


def test_gradient_penalty_formula_for_linear_critic():
    class LinearCritic(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.w = nn.Parameter(w)
        def forward(self, x):
            return (x.flatten(1) @ self.w).unsqueeze(-1)

    w = torch.tensor([0.6, 0.8])  # ||w||_2 = 1 -> penalty should be 0
    critic = LinearCritic(w)
    real = torch.randn(4, 2)
    fake = torch.randn(4, 2)
    gp = gradient_penalty(critic, real, fake, lambda_gp=1.0)
    expected = ((w.norm() - 1.0) ** 2)
    assert torch.allclose(gp, expected, atol=1e-5)


def test_gradient_penalty_nonnegative():
    torch.manual_seed(0)
    c = Critic()
    gp = gradient_penalty(c, torch.randn(3, 1, 32, 32), torch.randn(3, 1, 32, 32))
    assert gp.item() >= 0


def test_losses_backward_and_update():
    torch.manual_seed(0)
    g = build_model(get_config("smoke"))
    c = Critic()
    real = torch.randn(2, 1, 32, 32)
    fake = g(torch.randn(2, 32))
    lc = critic_loss(c, real, fake)
    lc.backward()
    assert c.net[0].weight.grad is not None
    c.zero_grad()
    lg = generator_loss(c, g(torch.randn(2, 32)))
    lg.backward()
    assert g.net[0].weight.grad is not None
