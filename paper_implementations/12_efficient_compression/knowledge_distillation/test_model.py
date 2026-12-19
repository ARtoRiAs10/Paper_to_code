import sys
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import distillation_loss, TeacherNet, StudentNet, build_model


def test_loss_manual_formula():
    torch.manual_seed(0)
    s = torch.randn(3, 4); t = torch.randn(3, 4); y = torch.tensor([0, 1, 2])
    T, alpha = 4.0, 0.5
    soft = F.kl_div(F.log_softmax(s / T, -1), F.softmax(t / T, -1), reduction="batchmean") * T * T
    hard = F.cross_entropy(s, y)
    expected = alpha * soft + (1 - alpha) * hard
    assert torch.allclose(distillation_loss(s, t, y, T, alpha), expected, atol=1e-6)


def test_temperature_scaling_effect():
    torch.manual_seed(0)
    s = torch.randn(3, 4); t = torch.randn(3, 4); y = torch.tensor([0, 1, 2])
    l_low = distillation_loss(s, t, y, temperature=1.0, alpha=1.0)
    l_high = distillation_loss(s, t, y, temperature=5.0, alpha=1.0)
    assert not torch.allclose(l_low, l_high)


def test_gradients_student_only():
    teacher = TeacherNet(); student = build_model(get_config("smoke"))
    x = torch.randn(4, 8); y = torch.randint(0, 4, (4,))
    with torch.no_grad():
        t_logits = teacher(x)
    loss = distillation_loss(student(x), t_logits, y)
    loss.backward()
    assert student.net[0].weight.grad is not None
    assert all(p.grad is None for p in teacher.parameters())
    assert torch.isfinite(loss)


def test_alpha_controls_soft_vs_hard():
    s = torch.randn(2, 4); t = torch.randn(2, 4); y = torch.tensor([0, 1])
    soft_only = distillation_loss(s, t, y, alpha=1.0)
    hard_only = distillation_loss(s, t, y, alpha=0.0)
    assert torch.allclose(hard_only, F.cross_entropy(s, y), atol=1e-6)
    assert not torch.allclose(soft_only, hard_only)


def test_student_training_fits_teacher():
    torch.manual_seed(0)
    cfg = get_config("smoke")
    teacher = TeacherNet().eval()
    student = build_model(cfg)
    x = torch.randn(8, 8)
    with torch.no_grad():
        t_logits = teacher(x)
    opt = torch.optim.Adam(student.parameters(), lr=cfg.lr)
    losses = []
    for _ in range(80):
        opt.zero_grad()
        loss = distillation_loss(student(x), t_logits, t_logits.argmax(-1))
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.5
