"""Knowledge Distillation (Hinton, Vinyals & Dean 2015)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


def distillation_loss(student_logits, teacher_logits, targets,
                      temperature: float = 4.0, alpha: float = 0.5):
    """alpha * soft-KL + (1 - alpha) * hard cross-entropy."""
    hard = F.cross_entropy(student_logits, targets)
    soft = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=-1),
        F.softmax(teacher_logits / temperature, dim=-1),
        reduction="batchmean",
    ) * (temperature ** 2)
    return alpha * soft + (1 - alpha) * hard


class TeacherNet(nn.Module):
    def __init__(self, input_dim: int = 8, hidden: int = 32, num_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, num_classes))

    def forward(self, x):
        return self.net(x)


class StudentNet(nn.Module):
    def __init__(self, input_dim: int = 8, hidden: int = 16, num_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, num_classes))

    def forward(self, x):
        return self.net(x)


def build_model(config: Config = None) -> StudentNet:
    if config is None:
        config = get_config("smoke")
    return StudentNet(input_dim=config.model_kwargs.get("input_dim", 8),
                      hidden=config.model_kwargs.get("hidden", 16),
                      num_classes=config.model_kwargs.get("num_classes", 4))


if __name__ == "__main__":
    cfg = get_config("smoke")
    teacher = TeacherNet()
    student = build_model(cfg)
    x = torch.randn(4, 8)
    y = torch.randint(0, 4, (4,))
    print("KD loss:", float(distillation_loss(student(x), teacher(x), y)))
