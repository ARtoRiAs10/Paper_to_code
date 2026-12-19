import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import SmallCNN, pgd_attack, adversarial_train_step, robust_accuracy, build_model


def test_pgd_linf_budget_and_range():
    torch.manual_seed(0)
    m = build_model(get_config("smoke"))
    x = torch.rand(4, 3, 16, 16)
    y = torch.randint(0, 4, (4,))
    x_adv = pgd_attack(m, x, y, eps=0.1, alpha=0.025, steps=5)
    assert x_adv.shape == x.shape
    assert (x_adv - x).abs().max().item() <= 0.1 + 1e-5
    assert x_adv.min() >= -1e-6 and x_adv.max() <= 1.0 + 1e-6


def test_pgd_stronger_than_single_step_on_linear():
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    x = torch.rand(4, 4)
    y = torch.randint(0, 2, (4,))
    eps, alpha, steps = 0.2, 0.05, 5
    adv_pgd = pgd_attack(model, x, y, eps=eps, alpha=alpha, steps=steps)
    # one-step FGSM
    x_req = x.clone().requires_grad_(True)
    grad = torch.autograd.grad(F.cross_entropy(model(x_req), y), x_req)[0]
    adv_fgsm = (x + eps * grad.sign()).clamp(0, 1)
    loss_pgd = F.cross_entropy(model(adv_pgd), y).item()
    loss_fgsm = F.cross_entropy(model(adv_fgsm), y).item()
    assert loss_pgd >= loss_fgsm - 1e-5


def test_pgd_deterministic_without_random_start():
    torch.manual_seed(0)
    m = build_model(get_config("smoke"))
    x = torch.rand(2, 3, 16, 16)
    y = torch.randint(0, 4, (2,))
    a = pgd_attack(m, x, y, eps=0.1, alpha=0.05, steps=3)
    b = pgd_attack(m, x, y, eps=0.1, alpha=0.05, steps=3)
    assert torch.allclose(a, b)


def test_adversarial_train_step_updates_params():
    torch.manual_seed(0)
    m = build_model(get_config("smoke"))
    opt = torch.optim.SGD(m.parameters(), lr=0.01)
    w0 = m.net[0].weight.clone()
    loss = adversarial_train_step(m, torch.rand(2, 3, 16, 16),
                                  torch.randint(0, 4, (2,)), opt, steps=2)
    assert loss > 0
    assert not torch.allclose(m.net[0].weight, w0)


def test_robust_accuracy_range():
    m = build_model(get_config("smoke"))
    acc = robust_accuracy(m, torch.rand(2, 3, 16, 16), torch.randint(0, 4, (2,)), steps=2)
    assert 0.0 <= acc <= 1.0
