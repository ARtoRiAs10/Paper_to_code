import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import dino_loss, update_center, DINO, build_model


def test_dino_loss_finite_and_nonnegative():
    s = torch.randn(4, 16); t = torch.randn(4, 16); c = torch.zeros(16)
    loss = dino_loss(s, t, c)
    assert torch.isfinite(loss) and loss.item() >= 0


def test_dino_loss_matches_cross_entropy():
    torch.manual_seed(0)
    s = torch.randn(3, 8); t = torch.randn(3, 8); c = torch.randn(8)
    expected = -(torch.softmax((t - c) / 0.04, -1) * torch.log_softmax(s / 0.1, -1)).sum(-1).mean()
    assert torch.allclose(dino_loss(s, t, c, 0.1, 0.04), expected, atol=1e-6)


def test_update_center():
    c = torch.zeros(4)
    t = torch.ones(2, 4) * 2.0
    c2 = update_center(c, t, momentum=0.9)
    assert torch.allclose(c2, torch.full((4,), 0.2))


def test_student_gradients_teacher_none():
    m = build_model(get_config("smoke"))
    loss, _, _ = m(torch.randn(4, 64), torch.randn(4, 64))
    loss.backward()
    assert m.student_encoder[0].weight.grad is not None
    assert m.teacher_encoder[0].weight.grad is None


def test_teacher_ema_moves_and_center_buffer():
    torch.manual_seed(0)
    m = build_model(get_config("smoke"))
    before = m.teacher_encoder[0].weight.clone()
    with torch.no_grad():
        m.student_encoder[0].weight.add_(0.5)  # perturb student so EMA moves teacher
    loss, t1, t2 = m(torch.randn(4, 64), torch.randn(4, 64))
    m.update_teacher()
    m.update_center_buffer(t1)
    assert not torch.allclose(before, m.teacher_encoder[0].weight)
    assert m.center.abs().sum() > 0


def test_student_fits_fixed_teacher_distribution():
    torch.manual_seed(0)
    s = torch.randn(4, 16, requires_grad=True)
    t = torch.randn(4, 16).detach()
    c = torch.zeros(16)
    opt = torch.optim.SGD([s], lr=0.1)
    losses = []
    for _ in range(80):
        opt.zero_grad()
        loss = dino_loss(s, t, c)
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_trainer_step_updates_student_and_tracks_center():
    torch.manual_seed(0)
    cfg = get_config("smoke")
    m = build_model(cfg)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=cfg.lr)
    x1 = torch.randn(4, 64); x2 = torch.randn(4, 64)
    w0 = m.student_encoder[0].weight.clone()
    for _ in range(5):
        opt.zero_grad()
        loss, t1, t2 = m(x1, x2)
        loss.backward(); opt.step()
        m.update_teacher(); m.update_center_buffer(torch.cat([t1, t2]))
    assert torch.isfinite(loss)
    assert not torch.allclose(m.student_encoder[0].weight, w0)
    assert m.center.abs().sum() > 0
