"""Reference solution — 08 GRPO (Group Relative Policy Optimisation)."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def compute_group_advantages(
    rewards: torch.Tensor,
    group_size: Optional[int] = None,
    unbiased: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Group-relative advantage: (r - mean_group) / (std_group + eps)."""
    if rewards.dim() == 1:
        if group_size is None:
            raise ValueError("group_size required for 1D rewards")
        r = rewards.view(-1, group_size)
        shape = rewards.shape
    elif rewards.dim() == 2:
        r = rewards
        shape = rewards.shape
    else:
        raise ValueError("rewards must be 1D or 2D")

    mean = r.mean(dim=-1, keepdim=True)
    centered = r - mean
    std = r.std(dim=-1, keepdim=True, unbiased=unbiased) if r.shape[-1] > 1 else torch.ones_like(mean)
    return (centered / (std + eps)).view(shape)


def grpo_surrogate(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
) -> torch.Tensor:
    """Per-token clipped surrogate: min(ratio*A, clip(ratio,1±eps)*A)."""
    if advantages.dim() == 1:
        advantages = advantages.unsqueeze(-1).expand_as(logp)
    ratio = torch.exp(logp - old_logp)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    return torch.minimum(surr1, surr2)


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
    """GRPO loss = -mean(surrogate - beta * KL_k3) over response tokens."""
    if mask is None:
        mask = torch.ones_like(logp)
    surrogate = grpo_surrogate(logp, old_logp, advantages, clip_eps)
    log_ref_ratio = ref_logp - logp
    kl = torch.clamp(torch.exp(log_ref_ratio) - log_ref_ratio - 1.0, min=0.0)
    per_token = surrogate - kl_coef * kl
    token_counts = mask.sum(dim=-1).clamp(min=1.0)
    per_response = (per_token * mask).sum(dim=-1) / token_counts
    loss = -per_response.mean()
    if not return_stats:
        return loss
    ratio = torch.exp(logp - old_logp)
    valid = mask > 0
    stats = {
        "loss": loss.detach().item(),
        "kl": kl[valid].mean().detach().item() if valid.any() else kl.mean().detach().item(),
        "ratio_mean": ratio[valid].mean().detach().item() if valid.any() else ratio.mean().detach().item(),
        "clip_fraction": ((ratio[valid] - 1.0).abs() > clip_eps).float().mean().detach().item() if valid.any() else 0.0,
    }
    return loss, stats
