"""Tests for 08 GRPO."""
import importlib
import math
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

impl = importlib.import_module(os.environ.get("EXERCISE_IMPL", "solution"))


def test_group_advantages_mean_zero_std_one():
    rewards = torch.tensor([[1.0, 0.0, 0.0, 1.0], [2.0, 1.0, 0.0, 1.0]])
    adv = impl.compute_group_advantages(rewards)
    assert torch.allclose(adv.mean(-1), torch.zeros(2), atol=1e-5)
    assert torch.allclose(adv.std(-1, unbiased=True), torch.ones(2), atol=1e-4)


def test_group_advantages_1d_group_size():
    rewards = torch.tensor([1.0, 0.0, 0.0, 1.0])
    adv = impl.compute_group_advantages(rewards, group_size=4)
    assert adv.shape == rewards.shape
    assert adv.mean().item() == 0.0 or abs(adv.mean().item()) < 1e-6


def test_identical_rewards_zero_advantage():
    adv = impl.compute_group_advantages(torch.ones(2, 4))
    assert torch.allclose(adv, torch.zeros_like(adv), atol=1e-6)


def test_surrogate_manual():
    # ratio = 2 (batch0), 0.5 (batch1)
    logp = torch.log(torch.tensor([[0.8, 0.8], [0.1, 0.1]]))
    old = torch.log(torch.tensor([[0.4, 0.4], [0.2, 0.2]]))
    adv = torch.tensor([1.0, -1.0])
    surr = impl.grpo_surrogate(logp, old, adv, clip_eps=0.2)
    # batch0: min(2*1, 1.2*1) = 1.2 ; batch1: min(0.5*-1, 0.8*-1) = -0.8
    assert torch.allclose(surr[0], torch.full((2,), 1.2), atol=1e-5)
    assert torch.allclose(surr[1], torch.full((2,), -0.8), atol=1e-5)


def test_clipping_stops_gradient():
    old = torch.full((1, 3), math.log(0.1))
    logp = torch.full((1, 3), math.log(0.9), requires_grad=True)
    adv = torch.tensor([1.0])
    surr = impl.grpo_surrogate(logp, old, adv, clip_eps=0.2)
    loss = -surr.mean()
    loss.backward()
    assert torch.allclose(logp.grad, torch.zeros_like(logp.grad), atol=1e-6)


def test_grpo_loss_with_kl_and_stats():
    base = torch.log(torch.tensor([[0.5, 0.5], [0.5, 0.5]]))
    adv = torch.tensor([1.0, -1.0])
    loss, stats = impl.grpo_loss(base, base, base, adv, kl_coef=0.0, return_stats=True)
    assert abs(loss.item()) < 1e-6
    assert stats["kl"] == 0.0
    assert stats["ratio_mean"] == 1.0

    ref = torch.log(torch.tensor([[0.2, 0.2], [0.2, 0.2]]))
    loss2, stats2 = impl.grpo_loss(base, base, ref, torch.zeros(2), kl_coef=1.0, return_stats=True)
    assert stats2["kl"] > 0
    assert loss2.item() > 0


def test_grpo_loss_mask():
    base = torch.log(torch.tensor([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]))
    adv = torch.tensor([1.0, 1.0])
    mask = torch.tensor([[0.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
    loss = impl.grpo_loss(base, base, base, adv, mask=mask)
    assert torch.allclose(base, base)  # sanity
    # surrogate with A=1 and zero KL = 1 for all tokens -> loss = -1
    assert abs(loss.item() + 1.0) < 1e-5
