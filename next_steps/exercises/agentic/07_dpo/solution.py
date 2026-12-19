"""Reference solution — 07 Direct Preference Optimisation (DPO)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class DPOConfig:
    beta: float = 0.1


def dpo_loss(
    logps_chosen: torch.Tensor,
    logps_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    beta: float = 0.1,
    return_stats: bool = False,
):
    """DPO loss (Rafailov et al. 2023, Eq. 7).

    L = -log sigmoid( beta * [ (log pi(y_w) - log pi_ref(y_w))
                              - (log pi(y_l) - log pi_ref(y_l)) ] )
    """
    chosen_rewards = beta * (logps_chosen - ref_chosen)
    rejected_rewards = beta * (logps_rejected - ref_rejected)
    logits = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(logits).mean()
    if not return_stats:
        return loss
    stats = {
        "loss": loss.detach().item(),
        "chosen_reward": chosen_rewards.mean().detach().item(),
        "rejected_reward": rejected_rewards.mean().detach().item(),
        "reward_margin": logits.mean().detach().item(),
        "preference_accuracy": (logits > 0).float().mean().detach().item(),
    }
    return loss, stats


def toy_dpo_training(steps: int = 50, beta: float = 1.0, lr: float = 0.1) -> dict:
    """Optimise two scalar log-prob deltas on a toy preference pair."""
    base_chosen = torch.log(torch.tensor(0.5))
    base_rejected = torch.log(torch.tensor(0.5))
    delta_chosen = torch.tensor(0.0, requires_grad=True)
    delta_rejected = torch.tensor(0.0, requires_grad=True)
    opt = torch.optim.SGD([delta_chosen, delta_rejected], lr=lr)

    initial_margin = 0.0
    final_margin = 0.0
    for step in range(steps):
        opt.zero_grad()
        lc = base_chosen + delta_chosen
        lr_ = base_rejected + delta_rejected
        loss, stats = dpo_loss(lc, lr_, base_chosen, base_rejected, beta=beta, return_stats=True)
        loss.backward()
        opt.step()
        if step == 0:
            initial_margin = stats["reward_margin"]
        final_margin = stats["reward_margin"]
    return {"initial_margin": initial_margin, "final_margin": final_margin,
            "loss": loss.item(), "delta_chosen": delta_chosen.item(),
            "delta_rejected": delta_rejected.item()}
