"""YOUR TASK — 08 GRPO (Group Relative Policy Optimisation).

Implement the group-relative advantage + clipped objective. Read the README.
Run: EXERCISE_IMPL=exercise pytest test_exercise.py -v
"""
from __future__ import annotations

from typing import Optional

import torch


def compute_group_advantages(
    rewards: torch.Tensor,
    group_size: Optional[int] = None,
    unbiased: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Return (r - mean_group) / (std_group + eps), same shape as rewards."""
    raise NotImplementedError("TODO: group-relative advantage normalisation")


def grpo_surrogate(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
) -> torch.Tensor:
    """Per-token min(ratio*A, clip(ratio, 1±eps)*A) with ratio=exp(logp-old)."""
    raise NotImplementedError("TODO: clipped surrogate")


def grpo_loss(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
    kl_coef: float = 0.0,
    mask: Optional[torch.Tensor] = None,
    return_stats: bool = False,
):
    """GRPO loss = -mean_over_responses((surrogate - kl_coef * KL_k3) mean over tokens)."""
    raise NotImplementedError("TODO: GRPO objective with k3 KL and masking")
