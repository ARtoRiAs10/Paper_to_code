"""
DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models
Implementation based on: https://arxiv.org/abs/2402.03300

This implementation focuses on the paper's key algorithmic contribution:
**GRPO — Group Relative Policy Optimization** (Section 4.1), a critic-free
policy-gradient method for RL with verifiable rewards (RLVR).

Key equations (paper Eq. 3-4):
    A_i = (r_i - mean(r_1..r_G)) / std(r_1..r_G)                        (group-relative advantage)
    ratio_{i,t} = pi_theta(o_{i,t} | q, o_{i,<t}) / pi_old(...)
    J_GRPO = E[ 1/G sum_i 1/|o_i| sum_t (
                  min(ratio_{i,t} * A_i, clip(ratio_{i,t}, 1-eps, 1+eps) * A_i)
                  - beta * D_KL(pi_theta || pi_ref)
              ) ]
    D_KL = pi_ref/pi_theta - log(pi_ref/pi_theta) - 1      (k3 unbiased estimator)

Unlike PPO, GRPO removes the value network (critic) by using the **group**
of sampled outputs for the same prompt as the baseline.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Config
# ============================================================

@dataclass
class GRPOConfig:
    """Hyper-parameters for GRPO."""
    group_size: int = 4           # G: completions sampled per prompt
    clip_eps: float = 0.2         # PPO-style clipping eps
    kl_coef: float = 0.04         # beta: KL penalty coefficient
    lr: float = 1e-3
    max_grad_norm: float = 1.0
    epochs_per_batch: int = 1
    loss_type: str = "grpo"       # "grpo" (per-response) | "dr_grpo" (Dr. GRPO, token-mean)
    advantage_eps: float = 1e-8
    device: str = "cpu"


# ============================================================
# Group-relative advantage
# ============================================================

def compute_group_advantages(
    rewards: torch.Tensor,
    group_size: Optional[int] = None,
    unbiased_std: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Compute GRPO group-relative advantages.

    A_i = (r_i - mean(r_group)) / (std(r_group) + eps)

    Args:
        rewards: (B*G,) or (B, G) tensor of scalar rewards.
        group_size: G. If None and 2D, inferred from shape[-1]; if 1D required.
        unbiased_std: use Bessel-corrected std (n-1) when True.
        eps: numerical stability.
    Returns:
        advantages with the same shape as rewards.
    """
    if rewards.dim() == 1:
        if group_size is None:
            raise ValueError("group_size must be provided for 1D rewards")
        if rewards.numel() % group_size != 0:
            raise ValueError(
                f"rewards numel {rewards.numel()} not divisible by group_size {group_size}"
            )
        rewards_2d = rewards.view(-1, group_size)
        original_shape = rewards.shape
    elif rewards.dim() == 2:
        rewards_2d = rewards
        original_shape = rewards.shape
    else:
        raise ValueError("rewards must be 1D (B*G) or 2D (B, G)")

    mean = rewards_2d.mean(dim=-1, keepdim=True)
    centered = rewards_2d - mean
    if rewards_2d.shape[-1] > 1:
        denominator = rewards_2d.std(dim=-1, keepdim=True, unbiased=unbiased_std)
    else:
        denominator = torch.ones_like(mean)
    advantages = centered / (denominator + eps)
    return advantages.view(original_shape)


# ============================================================
# GRPO objective
# ============================================================

def grpo_loss(
    logprobs: torch.Tensor,          # (B, T) log pi_theta(a_t | s)
    old_logprobs: torch.Tensor,      # (B, T) log pi_old
    ref_logprobs: torch.Tensor,      # (B, T) log pi_ref
    advantages: torch.Tensor,        # (B,) per-response or (B, T) per-token
    config: GRPOConfig,
    mask: Optional[torch.Tensor] = None,   # (B, T) 1 for response tokens
    return_stats: bool = False,
):
    """
    Compute the GRPO loss (to be minimized).

    Per-token objective:
        min(ratio * A, clip(ratio, 1-eps, 1+eps) * A) - beta * KL_k3
    Loss = - average over response tokens; for ``loss_type="grpo"`` each
    response is first averaged over its |o_i| tokens and then over the G
    responses per prompt (paper Eq. 4).

    Args:
        logprobs: current policy log-probs of the sampled tokens.
        old_logprobs: behaviour policy log-probs (from sampling time).
        ref_logprobs: reference policy log-probs (frozen SFT model).
        advantages: group-relative advantages. If (B,) broadcast over T.
        config: GRPOConfig.
        mask: optional completion mask (1 = completion token, 0 = prompt/pad).
        return_stats: also return diagnostics dict.
    """
    if advantages.dim() == 1:
        advantages = advantages.unsqueeze(-1).expand_as(logprobs)

    if mask is None:
        mask = torch.ones_like(logprobs)

    # Probability ratio
    log_ratio = logprobs - old_logprobs
    ratio = torch.exp(log_ratio)

    # Clipped surrogate
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps) * advantages
    surrogate = torch.minimum(surr1, surr2)

    # Unbiased k3 KL estimator (always >= 0): pi_ref/pi_theta - log(pi_ref/pi_theta) - 1
    log_ref_ratio = ref_logprobs - logprobs
    kl = torch.exp(log_ref_ratio) - log_ref_ratio - 1.0
    kl = torch.clamp(kl, min=0.0)

    per_token_obj = surrogate - config.kl_coef * kl

    if config.loss_type == "dr_grpo":
        # Dr. GRPO: normalize by the same constant (max length) across tokens
        denom = mask.sum().clamp(min=1.0)
        loss = -(per_token_obj * mask).sum() / denom
    else:
        # Response-level normalization: 1/|o_i| per response, then mean over batch (G responses)
        token_counts = mask.sum(dim=-1).clamp(min=1.0)
        per_response = (per_token_obj * mask).sum(dim=-1) / token_counts
        loss = -per_response.mean()

    if not return_stats:
        return loss

    with torch.no_grad():
        valid = mask > 0
        ratio_det = ratio[valid] if valid.any() else ratio.flatten()
        stats = {
            "loss": loss.detach().item(),
            "kl": kl[valid].mean().item() if valid.any() else kl.mean().item(),
            "ratio_mean": ratio_det.mean().item(),
            "clip_fraction": ((ratio_det - 1.0).abs() > config.clip_eps).float().mean().item(),
            "advantage_mean": advantages.mean().item(),
        }
    return loss, stats


# ============================================================
# A tiny causal LM for demos / tests (not the 7B DeepSeekMath)
# ============================================================

class TinyCausalLM(nn.Module):
    """Minimal causal transformer language model used for toy RL tests."""

    def __init__(
        self,
        vocab_size: int = 16,
        d_model: int = 32,
        n_layers: int = 1,
        n_heads: int = 2,
        max_seq_len: int = 16,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.head_dim = d_model // n_heads
        self.n_heads = n_heads
        self.max_seq_len = max_seq_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
                dropout=0.0, batch_first=True, norm_first=True, activation="gelu",
            )
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return logits (B, T, V)."""
        B, T = input_ids.shape
        positions = torch.arange(T, device=input_ids.device)
        x = self.tok_emb(input_ids) + self.pos_emb(positions).unsqueeze(0)
        causal = torch.triu(
            torch.ones(T, T, device=input_ids.device, dtype=torch.bool), diagonal=1
        )
        for blk in self.blocks:
            x = blk(x, src_mask=causal)
        x = self.norm(x)
        return self.head(x)


def sequence_logprobs(
    logits: torch.Tensor,     # (B, T, V)
    input_ids: torch.Tensor,  # (B, T)
) -> torch.Tensor:
    """Log-probability of each token given previous tokens: (B, T)."""
    log_probs = F.log_softmax(logits, dim=-1)
    return log_probs.gather(-1, input_ids.unsqueeze(-1)).squeeze(-1)


# ============================================================
# Toy verifiable-reward environment (math-like)
# ============================================================

class ToyArithmeticReward:
    """
    Toy RLVR environment: prompt gives a target token; the policy must
    complete the sequence with that token repeated (deterministic check).

    reward(prompt_sequence, completion) = 1.0 if all completion tokens equal
    the target (last prompt token modulo vocab), else 0.0.
    """

    def __init__(self, vocab_size: int = 8):
        self.vocab_size = vocab_size

    def __call__(self, prompts: torch.Tensor, completions: torch.Tensor) -> torch.Tensor:
        """prompts: (B, P), completions: (B, G, C) -> rewards (B, G)."""
        targets = prompts[:, -1] % self.vocab_size  # (B,)
        # A completion earns reward if it matches the target pattern on every position.
        match = (completions == targets[:, None, None]).all(dim=-1).float()
        # Partial credit: fraction of matching tokens (makes learning easier in smoke tests)
        frac = (completions == targets[:, None, None]).float().mean(dim=-1)
        return 0.5 * match + 0.5 * frac


# ============================================================
# GRPO Trainer
# ============================================================

@dataclass
class GRPOStats:
    loss: float = 0.0
    reward_mean: float = 0.0
    kl: float = 0.0
    clip_fraction: float = 0.0
    ratio_mean: float = 1.0


class GRPOTrainer:
    """
    Minimal GRPO trainer for causal language models.

    Loop per batch of prompts:
      1. Sample G completions per prompt with the current policy (no grad).
      2. Score completions with `reward_fn` -> rewards (B, G).
      3. Compute group-relative advantages (per prompt group).
      4. Compute log-probs under current/old/reference policy.
      5. Minimize GRPO loss with clipping + KL penalty.
    """

    def __init__(
        self,
        policy: nn.Module,
        ref_policy: Optional[nn.Module] = None,
        reward_fn: Optional[Callable] = None,
        config: Optional[GRPOConfig] = None,
        prompt_len: int = 1,
        completion_len: int = 4,
        vocab_size: int = 8,
    ):
        self.config = config or GRPOConfig()
        self.policy = policy
        self.ref_policy = ref_policy if ref_policy is not None else copy.deepcopy(policy)
        for p in self.ref_policy.parameters():
            p.requires_grad_(False)
        self.ref_policy.eval()
        self.old_policy = copy.deepcopy(policy)
        for p in self.old_policy.parameters():
            p.requires_grad_(False)
        self.old_policy.eval()

        self.reward_fn = reward_fn or ToyArithmeticReward(vocab_size)
        self.prompt_len = prompt_len
        self.completion_len = completion_len
        self.vocab_size = vocab_size

        self.optimizer = torch.optim.AdamW(
            [p for p in self.policy.parameters() if p.requires_grad],
            lr=self.config.lr,
        )

    @torch.no_grad()
    def sample_group(self, prompts: torch.Tensor, group_size: int) -> torch.Tensor:
        """Sample G completions per prompt -> (B, G, C)."""
        B, P = prompts.shape
        policy_device = next(self.policy.parameters()).device
        prompts = prompts.to(policy_device)
        completions = []
        for _ in range(group_size):
            seq = prompts.clone()
            for _ in range(self.completion_len):
                logits = self.policy(seq)[:, -1, :]
                probs = F.softmax(logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
                seq = torch.cat([seq, next_tok], dim=1)
            completions.append(seq[:, P:])
        return torch.stack(completions, dim=1)  # (B, G, C)

    def _sequence_logprobs_for_completions(
        self, model: nn.Module, prompts: torch.Tensor, completions_flat: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute completion-token log-probs.

        prompts: (B, P); completions_flat: (B*G, C) aligned row-major with prompts.repeat_interleave(G).
        Returns (B*G, C).
        """
        B = prompts.shape[0]
        G = completions_flat.shape[0] // B
        prompts_exp = prompts.repeat_interleave(G, dim=0)
        full = torch.cat([prompts_exp, completions_flat], dim=1)
        logits = model(full)
        # logits at positions P-1 .. P+C-2 predict completion tokens P .. P+C-1
        P = prompts.shape[1]
        pred_logits = logits[:, P - 1:P - 1 + self.completion_len, :]
        log_probs = F.log_softmax(pred_logits, dim=-1)
        tok_logprobs = log_probs.gather(-1, completions_flat.unsqueeze(-1)).squeeze(-1)
        return tok_logprobs

    def step(self, prompts: torch.Tensor) -> GRPOStats:
        """One GRPO update step on a batch of prompts."""
        B = prompts.shape[0]
        G = self.config.group_size
        self.policy.train()

        # 1. Sample G completions per prompt
        completions = self.sample_group(prompts, G)              # (B, G, C)
        completions_flat = completions.view(B * G, self.completion_len)

        # 2. Rewards -> (B, G)
        rewards = self.reward_fn(prompts, completions)
        if rewards.dim() == 1:
            rewards = rewards.view(B, G)

        # 3. Group-relative advantages -> (B, G) -> flatten (B*G,)
        advantages = compute_group_advantages(rewards, group_size=G)
        advantages_flat = advantages.reshape(-1)

        # 4. Old/ref logprobs
        with torch.no_grad():
            old_lp = self._sequence_logprobs_for_completions(
                self.old_policy, prompts, completions_flat
            )
            ref_lp = self._sequence_logprobs_for_completions(
                self.ref_policy, prompts, completions_flat
            )

        stats = GRPOStats()
        for _ in range(self.config.epochs_per_batch):
            cur_lp = self._sequence_logprobs_for_completions(
                self.policy, prompts, completions_flat
            )
            loss, loss_stats = grpo_loss(
                cur_lp, old_lp, ref_lp, advantages_flat, self.config, return_stats=True
            )
            self.optimizer.zero_grad()
            loss.backward()
            if self.config.max_grad_norm > 0:
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
            self.optimizer.step()

        # Refresh old policy after update (PPO-style periodic update; here each step)
        self.old_policy = copy.deepcopy(self.policy)
        for p in self.old_policy.parameters():
            p.requires_grad_(False)
        self.old_policy.eval()

        stats.loss = loss_stats["loss"]
        stats.reward_mean = rewards.mean().item()
        stats.kl = loss_stats["kl"]
        stats.clip_fraction = loss_stats["clip_fraction"]
        stats.ratio_mean = loss_stats["ratio_mean"]
        return stats


# ============================================================
# Example / smoke test
# ============================================================

if __name__ == "__main__":
    print("Testing DeepSeekMath GRPO implementation...")
    torch.manual_seed(0)

    # 1) Group advantages
    r = torch.tensor([[1.0, 0.0, 0.0, 1.0], [2.0, 1.0, 0.0, 1.0]])
    adv = compute_group_advantages(r)
    print("advantages:", adv)
    assert torch.allclose(adv.mean(-1), torch.zeros(2), atol=1e-5)

    # 2) Loss with toy tensors
    cfg = GRPOConfig(group_size=4, clip_eps=0.2, kl_coef=0.04)
    logp = torch.log(torch.tensor([[0.5, 0.5], [0.5, 0.5]]))
    old = logp.clone()
    ref = logp.clone()
    a = torch.tensor([1.0, -1.0])
    loss = grpo_loss(logp, old, ref, a, cfg)
    print("grpo loss (ratio=1, kl=0, A mean 0):", loss.item())

    # 3) Train tiny policy on toy arithmetic reward
    torch.manual_seed(42)
    policy = TinyCausalLM(vocab_size=8, d_model=32, n_layers=1, n_heads=2, max_seq_len=8)
    trainer = GRPOTrainer(
        policy,
        reward_fn=ToyArithmeticReward(vocab_size=8),
        config=GRPOConfig(group_size=4, lr=3e-3, kl_coef=0.0),
        prompt_len=1,
        completion_len=2,
        vocab_size=8,
    )
    prompts = torch.tensor([[3], [5]])
    initial = trainer.step(prompts)
    print(f"step 0: reward={initial.reward_mean:.3f} loss={initial.loss:.3f}")
    for i in range(1, 40):
        stats = trainer.step(prompts)
    print(f"step 39: reward={stats.reward_mean:.3f} loss={stats.loss:.3f} kl={stats.kl:.4f}")
    assert stats.reward_mean > initial.reward_mean, "GRPO should improve reward"
    print("\nAll tests passed!")