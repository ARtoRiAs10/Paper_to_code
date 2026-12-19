import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import byol_loss, ema_update, BYOL, build_model


def test_byol_loss_identical_is_zero():
    z = torch.randn(3, 16)
    loss = byol_loss(z, z, z, z)
    assert abs(loss.item()) < 1e-6


def test_byol_loss_range():
    p = torch.randn(4, 16)
    z = torch.randn(4, 16)
    loss = byol_loss(p, z, p, z)
    assert 0.0 <= loss.item() <= 4.0 + 1e-5


def test_ema_update_moves_target_toward_online():
    online = torch.nn.Linear(4, 4)
    target = torch.nn.Linear(4, 4)
    with torch.no_grad():
        target.weight.zero_()
    ema_update(online, target, tau=0.9)
    assert torch.allclose(target.weight, online.weight * 0.1, atol=1e-6)


def test_target_has_no_grad():
    m = build_model(get_config("smoke"))
    loss = m(torch.randn(4, 64), torch.randn(4, 64))
    loss.backward()
    assert m.online_encoder[0].weight.grad is not None
    assert m.target_encoder[0].weight.grad is None


def test_overfit_pair_loss_decreases():
    torch.manual_seed(0)
    cfg = get_config("smoke")
    m = build_model(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg.lr)
    x1 = torch.randn(4, 64); x2 = torch.randn(4, 64)
    losses = []
    for _ in range(80):
        opt.zero_grad()
        loss = m(x1, x2)
        loss.backward(); opt.step(); m.update_target(); losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_encoder_shape():
    m = build_model(get_config("smoke"))
    assert m.encode(torch.randn(4, 64)).shape == (4, 32)
