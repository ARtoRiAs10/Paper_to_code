"""DINO (Caron et al. 2021)."""
from __future__ import annotations
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


def mlp(in_dim, hidden, out_dim):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                         nn.Linear(hidden, out_dim))


class DINOHead(nn.Module):
    def __init__(self, in_dim: int = 32, hidden: int = 64, out_dim: int = 16):
        super().__init__()
        self.net = mlp(in_dim, hidden, out_dim)

    def forward(self, x):
        return self.net(x)


def dino_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
              center: torch.Tensor, temp_s: float = 0.1, temp_t: float = 0.04) -> torch.Tensor:
    """Cross-entropy between sharpened centered teacher and student distributions."""
    teacher_probs = F.softmax((teacher_logits - center) / temp_t, dim=-1).detach()
    student_log_probs = F.log_softmax(student_logits / temp_s, dim=-1)
    return -(teacher_probs * student_log_probs).sum(dim=-1).mean()


def update_center(center: torch.Tensor, teacher_logits: torch.Tensor,
                  momentum: float = 0.9) -> torch.Tensor:
    batch_mean = teacher_logits.mean(dim=0)
    return momentum * center + (1 - momentum) * batch_mean


class DINO(nn.Module):
    def __init__(self, input_dim: int = 64, hidden_dim: int = 64, repr_dim: int = 32,
                 out_dim: int = 16, tau: float = 0.996):
        super().__init__()
        self.tau = tau
        self.student_encoder = mlp(input_dim, hidden_dim, repr_dim)
        self.student_head = DINOHead(repr_dim, hidden_dim, out_dim)
        self.teacher_encoder = copy.deepcopy(self.student_encoder)
        self.teacher_head = copy.deepcopy(self.student_head)
        for p in list(self.teacher_encoder.parameters()) + list(self.teacher_head.parameters()):
            p.requires_grad_(False)
        self.register_buffer("center", torch.zeros(out_dim))

    def forward(self, x1, x2, temp_s: float = 0.1, temp_t: float = 0.04):
        s1 = self.student_head(self.student_encoder(x1))
        s2 = self.student_head(self.student_encoder(x2))
        with torch.no_grad():
            t1 = self.teacher_head(self.teacher_encoder(x1))
            t2 = self.teacher_head(self.teacher_encoder(x2))
        loss = (dino_loss(s1, t2, self.center, temp_s, temp_t) +
                dino_loss(s2, t1, self.center, temp_s, temp_t)) / 2
        return loss, t1, t2

    @torch.no_grad()
    def update_teacher(self):
        for p_s, p_t in zip(self.student_encoder.parameters(), self.teacher_encoder.parameters()):
            p_t.data.mul_(self.tau).add_(p_s.data, alpha=1 - self.tau)
        for p_s, p_t in zip(self.student_head.parameters(), self.teacher_head.parameters()):
            p_t.data.mul_(self.tau).add_(p_s.data, alpha=1 - self.tau)

    @torch.no_grad()
    def update_center_buffer(self, teacher_logits):
        self.center.copy_(update_center(self.center, teacher_logits))


def build_model(config: Config = None) -> DINO:
    if config is None:
        config = get_config("smoke")
    return DINO(input_dim=config.model_kwargs.get("input_dim", 64),
                hidden_dim=config.model_kwargs.get("hidden_dim", 64),
                repr_dim=config.model_kwargs.get("repr_dim", 32),
                out_dim=config.model_kwargs.get("out_dim", 16),
                tau=config.tau)


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    loss, _, _ = m(torch.randn(4, 64), torch.randn(4, 64))
    print("DINO loss:", float(loss))
