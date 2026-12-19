"""Tests for 07 DPO."""
import importlib
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

impl = importlib.import_module(os.environ.get("EXERCISE_IMPL", "solution"))


def test_dpo_loss_manual_value():
    lc = torch.tensor([-0.5, -0.4])
    lr = torch.tensor([-1.0, -0.9])
    rc = torch.tensor([-0.8, -0.6])
    rr = torch.tensor([-0.6, -0.7])
    beta = 0.1
    expected_logits = beta * ((lc - rc) - (lr - rr))
    expected = -F.logsigmoid(expected_logits).mean()
    loss = impl.dpo_loss(lc, lr, rc, rr, beta=beta)
    assert torch.allclose(loss, expected, atol=1e-6)


def test_dpo_loss_margin_zero_is_ln2():
    base = torch.log(torch.tensor([0.5]))
    loss = impl.dpo_loss(base, base, base, base, beta=0.1)
    assert abs(loss.item() - math.log(2)) < 1e-5


def test_dpo_stats():
    lc = torch.tensor([-0.2])
    lr = torch.tensor([-1.5])
    rc = torch.tensor([-0.6])
    rr = torch.tensor([-0.7])
    loss, stats = impl.dpo_loss(lc, lr, rc, rr, beta=0.1, return_stats=True)
    assert stats["reward_margin"] > 0
    assert stats["preference_accuracy"] == 1.0


def test_dpo_gradients_flow():
    lc = torch.tensor([-0.5], requires_grad=True)
    lr = torch.tensor([-1.0], requires_grad=True)
    rc = torch.tensor([-0.8])
    rr = torch.tensor([-0.6])
    loss = impl.dpo_loss(lc, lr, rc, rr, beta=0.1)
    loss.backward()
    assert lc.grad is not None and lr.grad is not None
    assert not torch.isnan(lc.grad).any()


def test_toy_training_increases_margin():
    res = impl.toy_dpo_training(steps=50, beta=1.0, lr=0.1)
    assert res["final_margin"] > res["initial_margin"] + 0.5
    assert res["final_margin"] > 0
    assert res["delta_chosen"] > res["delta_rejected"]
