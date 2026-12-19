"""YOUR TASK — 07 Direct Preference Optimisation (DPO).

Implement the closed-form DPO loss. Read the README.
Run: EXERCISE_IMPL=exercise pytest test_exercise.py -v
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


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
    """DPO loss = -log sigmoid(beta * [(lc - rc) - (lr - rr)]).

    If return_stats: also return dict with chosen_reward, rejected_reward,
    reward_margin, preference_accuracy, loss.
    """
    raise NotImplementedError("TODO: implement DPO loss")


def toy_dpo_training(steps: int = 50, beta: float = 1.0, lr: float = 0.1) -> dict:
    """Train two scalar deltas with DPO; return initial/final reward margin."""
    raise NotImplementedError("TODO: run toy DPO optimisation")
