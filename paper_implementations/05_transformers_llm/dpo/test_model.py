"""Tests for DPO."""
import sys
from pathlib import Path
import math
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import dpo_loss, DPOToyPolicy, build_model, toy_dpo_training


def test_dpo_loss_manual_value():
    lc = torch.tensor([-0.5, -0.4]); lr = torch.tensor([-1.0, -0.9])
    rc = torch.tensor([-0.8, -0.6]); rr = torch.tensor([-0.6, -0.7])
    beta = 0.1
    expected = -F.logsigmoid(beta * ((lc - rc) - (lr - rr))).mean()
    assert torch.allclose(dpo_loss(lc, lr, rc, rr, beta=beta), expected, atol=1e-6)


def test_dpo_loss_equal_policy_is_ln2():
    base = torch.log(torch.tensor([0.5]))
    assert abs(dpo_loss(base, base, base, base, beta=0.1).item() - math.log(2)) < 1e-5


def test_dpo_stats_and_gradients():
    lc = torch.tensor([-0.2], requires_grad=True)
    lr = torch.tensor([-1.5], requires_grad=True)
    rc = torch.tensor([-0.6]); rr = torch.tensor([-0.7])
    loss, stats = dpo_loss(lc, lr, rc, rr, beta=0.1, return_stats=True)
    loss.backward()
    assert stats["reward_margin"] > 0
    assert stats["preference_accuracy"] == 1.0
    assert lc.grad is not None and lr.grad is not None


def test_toy_training_increases_margin():
    res = toy_dpo_training(steps=50, beta=1.0, lr=0.1)
    assert res["final_margin"] > res["initial_margin"] + 0.5
    assert res["delta_chosen"] > res["delta_rejected"]


def test_policy_sequence_logprob():
    m = build_model(get_config("smoke"))
    ids = torch.randint(0, 16, (3, 6))
    lp = m.sequence_logprob(ids)
    assert lp.shape == (3,)
    assert (lp <= 0).all()


def test_dpo_training_step_on_policy():
    torch.manual_seed(0)
    m = build_model(get_config("smoke"))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    chosen = torch.randint(1, 16, (2, 5))
    rejected = torch.randint(1, 16, (2, 5))
    with torch.no_grad():
        ref_c = m.sequence_logprob(chosen)
        ref_r = m.sequence_logprob(rejected)
    for _ in range(20):
        opt.zero_grad()
        loss = dpo_loss(m.sequence_logprob(chosen), m.sequence_logprob(rejected),
                        ref_c, ref_r, beta=0.5)
        loss.backward(); opt.step()
    with torch.no_grad():
        margin = (m.sequence_logprob(chosen) - ref_c) - (m.sequence_logprob(rejected) - ref_r)
    assert margin.mean() > 0
