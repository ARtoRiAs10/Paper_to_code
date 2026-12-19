"""DPO loss (Rafailov et al. 2023, Eq. 7) + toy policy."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


def dpo_loss(logps_chosen: torch.Tensor, logps_rejected: torch.Tensor,
             ref_chosen: torch.Tensor, ref_rejected: torch.Tensor,
             beta: float = 0.1, return_stats: bool = False):
    """L = -log sigmoid(beta * [(lc - rc) - (lr - rr)])."""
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


class DPOToyPolicy(nn.Module):
    """Tiny policy scoring token sequences; used for smoke training."""
    def __init__(self, vocab_size: int = 16, dim: int = 32):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, ids):
        return self.head(self.emb(ids))

    def sequence_logprob(self, ids):
        logits = self.forward(ids)
        lp = F.log_softmax(logits[:, :-1], dim=-1)
        return lp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1).sum(dim=-1)


def build_model(config: Config = None) -> DPOToyPolicy:
    if config is None:
        config = get_config("smoke")
    return DPOToyPolicy(vocab_size=config.model_kwargs.get("vocab_size", 16),
                        dim=config.model_kwargs.get("dim", 32))


def toy_dpo_training(steps: int = 50, beta: float = 1.0, lr: float = 0.1):
    """Optimise two scalar deltas with DPO; returns initial/final margin."""
    base_c = torch.log(torch.tensor(0.5))
    base_r = torch.log(torch.tensor(0.5))
    dc = torch.tensor(0.0, requires_grad=True)
    dr = torch.tensor(0.0, requires_grad=True)
    opt = torch.optim.SGD([dc, dr], lr=lr)
    init = final = 0.0
    for step in range(steps):
        opt.zero_grad()
        loss, stats = dpo_loss(base_c + dc, base_r + dr, base_c, base_r,
                               beta=beta, return_stats=True)
        loss.backward(); opt.step()
        if step == 0:
            init = stats["reward_margin"]
        final = stats["reward_margin"]
    return {"initial_margin": init, "final_margin": final, "loss": loss.item(),
            "delta_chosen": dc.item(), "delta_rejected": dr.item()}


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    print("DPO smoke:", toy_dpo_training())
