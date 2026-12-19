"""
Tests for DeepSeekMath GRPO implementation.
Run with: pytest test_deepseekmath.py -v
"""
import copy
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from deepseekmath import (
    GRPOConfig,
    compute_group_advantages,
    grpo_loss,
    sequence_logprobs,
    TinyCausalLM,
    ToyArithmeticReward,
    GRPOTrainer,
    GRPOStats,
)


# ============================================================
# Group-relative advantages
# ============================================================

class TestGroupAdvantages:
    def test_shape_1d(self):
        rewards = torch.tensor([1.0, 0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0])
        adv = compute_group_advantages(rewards, group_size=4)
        assert adv.shape == rewards.shape

    def test_shape_2d(self):
        rewards = torch.tensor([[1.0, 0.0, 0.0, 1.0], [2.0, 1.0, 0.0, 1.0]])
        adv = compute_group_advantages(rewards)
        assert adv.shape == rewards.shape

    def test_group_mean_zero(self):
        rewards = torch.tensor([[1.0, 0.0, 0.0, 1.0], [2.0, 1.0, 0.0, 1.0]])
        adv = compute_group_advantages(rewards)
        assert torch.allclose(adv.mean(dim=-1), torch.zeros(2), atol=1e-5)

    def test_group_std_one(self):
        rewards = torch.tensor([[1.0, 0.0, 0.0, 1.0], [2.0, 1.0, 0.0, 1.0]])
        adv = compute_group_advantages(rewards)
        stds = adv.std(dim=-1, unbiased=True)
        assert torch.allclose(stds, torch.ones(2), atol=1e-4)

    def test_identical_rewards_zero_adv(self):
        rewards = torch.ones(2, 4)
        adv = compute_group_advantages(rewards)
        assert torch.allclose(adv, torch.zeros_like(adv), atol=1e-6)

    def test_batch_invariance(self):
        """Each group's advantage is independent of other groups."""
        r = torch.tensor([[1.0, 0.0, 0.0, 1.0], [2.0, 1.0, 0.0, 1.0]])
        adv = compute_group_advantages(r)
        adv0 = compute_group_advantages(r[0:1])
        assert torch.allclose(adv[0], adv0[0], atol=1e-5)

    def test_bad_group_size(self):
        with pytest.raises(ValueError):
            compute_group_advantages(torch.randn(5), group_size=2)
        with pytest.raises(ValueError):
            compute_group_advantages(torch.randn(4), group_size=None)


# ============================================================
# GRPO loss
# ============================================================

class TestGRPOLoss:
    def _cfg(self, **kw):
        base = dict(group_size=2, clip_eps=0.2, kl_coef=0.0)
        base.update(kw)
        return GRPOConfig(**base)

    def test_zero_kl_zero_adv(self):
        cfg = self._cfg()
        logp = torch.log(torch.tensor([[0.5, 0.5], [0.5, 0.5]]))
        a = torch.tensor([1.0, -1.0])
        loss = grpo_loss(logp, logp, logp, a, cfg)
        # min(ratio*) with ratio=1 and A mean 0 -> zero loss
        assert abs(loss.item()) < 1e-6

    def test_manual_surrogate(self):
        cfg = self._cfg(kl_coef=0.0, loss_type="grpo")
        # ratio = exp(logp - old) = 2 for batch 0, 0.5 for batch 1
        logp = torch.log(torch.tensor([[0.8, 0.8], [0.1, 0.1]]))
        old = torch.log(torch.tensor([[0.4, 0.4], [0.2, 0.2]]))
        ref = logp.clone()
        a = torch.tensor([1.0, -1.0])
        loss = grpo_loss(logp, old, ref, a, cfg)
        # batch0: ratio=2, clip=1.2 -> min(2*1, 1.2*1)=1.2
        # batch1: ratio=0.5, clip=0.8 -> min(0.5*-1, 0.8*-1) = -0.8 (min of -0.5, -0.8)
        # per_token_obj batch0 = 1.2, batch1 = -0.8 -> mean = 0.2 -> loss = -0.2
        assert math.isclose(loss.item(), -0.2, abs_tol=1e-5)

    def test_clipping_caps_gradient(self):
        """For positive advantage, very large ratio gets clipped => zero grad."""
        cfg = self._cfg(kl_coef=0.0)
        old = torch.full((1, 3), math.log(0.1))
        logp = torch.full((1, 3), math.log(0.9), requires_grad=True)
        ref = logp.detach().clone()
        a = torch.tensor([1.0])
        loss = grpo_loss(logp, old, ref, a, cfg)
        loss.backward()
        assert torch.allclose(logp.grad, torch.zeros_like(logp.grad), atol=1e-6)

    def test_no_clip_gradient_flows(self):
        cfg = self._cfg(clip_eps=10.0, kl_coef=0.0)
        old = torch.full((1, 3), math.log(0.5))
        logp = torch.full((1, 3), math.log(0.6), requires_grad=True)
        ref = logp.detach().clone()
        a = torch.tensor([1.0])
        loss = grpo_loss(logp, old, ref, a, cfg)
        loss.backward()
        assert logp.grad.abs().sum().item() > 0

    def test_kl_zero_when_equal(self):
        cfg = self._cfg(kl_coef=1.0)
        logp = torch.log(torch.tensor([[0.5, 0.5], [0.5, 0.5]]))
        a = torch.tensor([1.0, -1.0])
        loss, stats = grpo_loss(logp, logp, logp, a, cfg, return_stats=True)
        assert stats["kl"] == pytest.approx(0.0, abs=1e-6)

    def test_kl_positive_penalty(self):
        cfg = self._cfg(kl_coef=1.0)
        logp = torch.log(torch.tensor([[0.5, 0.5], [0.5, 0.5]]))
        old = logp.clone()
        ref = torch.log(torch.tensor([[0.2, 0.2], [0.2, 0.2]]))
        a = torch.zeros(2)
        loss, stats = grpo_loss(logp, old, ref, a, cfg, return_stats=True)
        assert stats["kl"] > 0
        assert loss.item() > 0  # penalized

    def test_mask_ignores_prompt_tokens(self):
        cfg = self._cfg(kl_coef=0.0)
        logp = torch.log(torch.tensor([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]))
        old = logp.clone()
        ref = logp.clone()
        a = torch.tensor([0.0, 0.0])
        mask = torch.tensor([[0.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
        loss = grpo_loss(logp, old, ref, a, cfg, mask=mask)
        assert abs(loss.item()) < 1e-6

    def test_mask_excludes_masked_tokens_effect(self):
        """Changing logprobs at masked positions must not change the loss."""
        cfg = self._cfg(kl_coef=0.0)
        a = torch.tensor([1.0, -1.0])
        mask = torch.tensor([[0.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
        old = torch.full((2, 3), math.log(0.5))
        ref = old.clone()
        lp1 = torch.log(torch.tensor([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]))
        lp2 = lp1.clone()
        lp2[mask == 0] = math.log(0.1)
        loss1 = grpo_loss(lp1, old, ref, a, cfg, mask=mask)
        loss2 = grpo_loss(lp2, old, ref, a, cfg, mask=mask)
        assert torch.allclose(loss1, loss2, atol=1e-5)

    def test_stats_keys(self):
        cfg = self._cfg()
        logp = torch.log(torch.tensor([[0.5, 0.5], [0.5, 0.5]]))
        a = torch.tensor([1.0, -1.0])
        loss, stats = grpo_loss(logp, logp, logp, a, cfg, return_stats=True)
        for key in ("loss", "kl", "ratio_mean", "clip_fraction", "advantage_mean"):
            assert key in stats

    def test_dr_grpo_loss_type(self):
        cfg = self._cfg(loss_type="dr_grpo", kl_coef=0.0)
        logp = torch.log(torch.tensor([[0.5, 0.5], [0.5, 0.5]]))
        a = torch.tensor([1.0, -1.0])
        loss, stats = grpo_loss(logp, logp, logp, a, cfg, return_stats=True)
        assert loss.ndim == 0


# ============================================================
# TinyCausalLM / Reward
# ============================================================

class TestTinyCausalLM:
    def test_forward_shape(self):
        model = TinyCausalLM(vocab_size=16, d_model=32, n_layers=1, n_heads=2, max_seq_len=8)
        x = torch.randint(0, 16, (2, 6))
        logits = model(x)
        assert logits.shape == (2, 6, 16)

    def test_causality(self):
        """Changing a future token must not affect earlier token logits."""
        model = TinyCausalLM(vocab_size=16, d_model=32, n_layers=1, n_heads=2, max_seq_len=8)
        model.eval()
        x1 = torch.randint(0, 16, (1, 6))
        x2 = x1.clone()
        x2[0, -1] = (x2[0, -1] + 1) % 16
        with torch.no_grad():
            y1 = model(x1)
            y2 = model(x2)
        assert torch.allclose(y1[:, :-1], y2[:, :-1], atol=1e-5)

    def test_sequence_logprobs(self):
        logits = torch.log_softmax(torch.randn(2, 5, 10), dim=-1)
        ids = torch.randint(0, 10, (2, 5))
        lp = sequence_logprobs(logits, ids)
        assert lp.shape == (2, 5)
        # logprobs <= 0
        assert (lp <= 1e-5).all()


class TestToyReward:
    def test_reward_range(self):
        env = ToyArithmeticReward(vocab_size=8)
        prompts = torch.tensor([[3], [5]])
        completions = torch.randint(0, 8, (2, 4, 3))
        r = env(prompts, completions)
        assert r.shape == (2, 4)
        assert (r >= 0).all() and (r <= 1).all()

    def test_perfect_completion_reward_one(self):
        env = ToyArithmeticReward(vocab_size=8)
        prompts = torch.tensor([[3]])
        completions = torch.full((1, 2, 3), 3)
        r = env(prompts, completions)
        assert torch.allclose(r, torch.ones_like(r))


# ============================================================
# GRPO Trainer
# ============================================================

class TestGRPOTrainer:
    @pytest.fixture
    def setup(self):
        torch.manual_seed(0)
        policy = TinyCausalLM(vocab_size=8, d_model=32, n_layers=1, n_heads=2, max_seq_len=8)
        cfg = GRPOConfig(group_size=4, lr=3e-3, kl_coef=0.0)
        trainer = GRPOTrainer(
            policy,
            reward_fn=ToyArithmeticReward(vocab_size=8),
            config=cfg,
            prompt_len=1,
            completion_len=2,
            vocab_size=8,
        )
        return trainer

    def test_sample_group_shape(self, setup):
        prompts = torch.tensor([[1], [2]])
        completions = setup.sample_group(prompts, group_size=4)
        assert completions.shape == (2, 4, 2)
        assert (completions >= 0).all() and (completions < 8).all()

    def test_step_returns_stats(self, setup):
        prompts = torch.tensor([[3], [5]])
        stats = setup.step(prompts)
        assert isinstance(stats, GRPOStats)
        assert 0.0 <= stats.reward_mean <= 1.0
        assert not math.isnan(stats.loss)

    def test_trainer_improves_reward(self, setup):
        prompts = torch.tensor([[3], [5]])
        first = setup.step(prompts)
        for _ in range(39):
            last = setup.step(prompts)
        assert last.reward_mean > first.reward_mean, (
            f"reward did not improve: {first.reward_mean} -> {last.reward_mean}"
        )
        assert last.reward_mean > 0.5

    def test_reference_policy_frozen(self, setup):
        before = [p.clone() for p in setup.ref_policy.parameters()]
        setup.step(torch.tensor([[1]]))
        for b, p in zip(before, setup.ref_policy.parameters()):
            assert torch.allclose(b, p)


# ============================================================
# Integration
# ============================================================

class TestIntegration:
    def test_gradients_flow(self):
        cfg = GRPOConfig(group_size=2, kl_coef=0.01)
        logp = torch.log(torch.tensor([[0.5, 0.5], [0.4, 0.6]])).requires_grad_(True)
        old = torch.log(torch.tensor([[0.5, 0.5], [0.5, 0.5]]))
        ref = old.clone()
        a = torch.tensor([1.0, -1.0])
        loss = grpo_loss(logp, old, ref, a, cfg)
        loss.backward()
        assert logp.grad is not None
        assert not torch.isnan(logp.grad).any()

    def test_trainer_full_loop(self):
        torch.manual_seed(1)
        policy = TinyCausalLM(vocab_size=8, d_model=32, n_layers=1, n_heads=2, max_seq_len=8)
        trainer = GRPOTrainer(
            policy,
            config=GRPOConfig(group_size=2, lr=1e-3, kl_coef=0.01),
            prompt_len=1, completion_len=2, vocab_size=8,
        )
        prompts = torch.tensor([[2]])
        stats = trainer.step(prompts)
        assert math.isfinite(stats.loss)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])