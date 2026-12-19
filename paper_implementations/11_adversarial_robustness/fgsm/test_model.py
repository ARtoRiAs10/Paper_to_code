import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import SmallCNN, fgsm_attack, adversarial_training_step, accuracy, build_model


def test_fgsm_linf_budget():
    torch.manual_seed(0)
    m = build_model(get_config("smoke"))
    x = torch.randn(4, 3, 16, 16)
    y = torch.randint(0, 4, (4,))
    eps = 0.1
    x_adv = fgsm_attack(m, x, y, eps)
    assert x_adv.shape == x.shape
    assert (x_adv - x).abs().max().item() <= eps + 1e-6


def test_fgsm_matches_gradient_sign_formula():
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    x = torch.randn(2, 4)
    y = torch.tensor([0, 1])
    eps = 0.1
    x_req = x.clone().requires_grad_(True)
    loss = F.cross_entropy(model(x_req), y)
    grad = torch.autograd.grad(loss, x_req)[0]
    expected = x + eps * grad.sign()
    got = fgsm_attack(model, x, y, eps)
    assert torch.allclose(got, expected, atol=1e-6)


def test_fgsm_increases_loss_on_linear():
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    x = torch.randn(4, 4)
    y = torch.randint(0, 2, (4,))
    clean = F.cross_entropy(model(x), y).item()
    adv = F.cross_entropy(model(fgsm_attack(model, x, y, 0.5)), y).item()
    assert adv >= clean - 1e-6


def test_adversarial_training_step_updates_params():
    torch.manual_seed(0)
    m = build_model(get_config("smoke"))
    opt = torch.optim.SGD(m.parameters(), lr=0.01)
    w0 = m.net[0].weight.clone()
    x = torch.randn(4, 3, 16, 16)
    y = torch.randint(0, 4, (4,))
    loss = adversarial_training_step(m, x, y, opt, eps=0.1)
    assert loss > 0
    assert not torch.allclose(m.net[0].weight, w0)


def test_accuracy_range():
    m = build_model(get_config("smoke"))
    acc = accuracy(m, torch.randn(4, 3, 16, 16), torch.randint(0, 4, (4,)))
    assert 0.0 <= acc <= 1.0
