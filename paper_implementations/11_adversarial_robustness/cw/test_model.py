import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from model import cw_margin, cw_raw_margin, cw_l2_objective, cw_l2_attack


def test_margin_formula():
    logits = torch.tensor([[1.0, 3.0, 2.0], [5.0, 1.0, 1.0]])
    y = torch.tensor([0, 0])
    # row 0: Z_0 - max(3,2) = 1-3 = -2 -> clamped to 0 (already adversarial)
    # row 1: Z_0 - max(1,1) = 4
    assert torch.allclose(cw_raw_margin(logits, y), torch.tensor([-2.0, 4.0]))
    assert torch.allclose(cw_margin(logits, y), torch.tensor([0.0, 4.0]))
    assert torch.allclose(cw_margin(logits, y, confidence=0.5), torch.tensor([0.0, 4.5]))


def test_objective_formula():
    delta = torch.ones(2, 3)
    margin = torch.tensor([1.0, 0.0])
    obj = cw_l2_objective(delta, margin, c=2.0)
    assert torch.allclose(obj, torch.tensor([3.0 + 2.0 * 1.0, 3.0]))


def test_attack_shape_and_finite():
    torch.manual_seed(0)
    model = nn.Linear(4, 3)
    x = torch.randn(2, 4)
    y = torch.randint(0, 3, (2,))
    adv = cw_l2_attack(model, x, y, steps=20, lr=0.05)
    assert adv.shape == x.shape
    assert torch.isfinite(adv).all()


def test_attack_reduces_margin_on_linear_model():
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    x = torch.randn(4, 4)
    y = model(x).argmax(dim=-1)  # correct labels -> raw margin > 0
    margin_before = cw_raw_margin(model(x), y).sum().item()
    adv = cw_l2_attack(model, x, y, steps=200, lr=0.05, c=5.0)
    margin_after = cw_raw_margin(model(adv), y).sum().item()
    assert margin_after < margin_before


def test_attack_has_nonzero_perturbation():
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    x = torch.randn(2, 4)
    y = torch.randint(0, 2, (2,))
    adv = cw_l2_attack(model, x, y, steps=30, lr=0.05)
    assert (adv - x).abs().sum().item() > 0
