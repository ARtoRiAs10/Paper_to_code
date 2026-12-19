import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import FlowMatching, VelocityMLP, build_model


def test_interpolate_closed_form():
    x0 = torch.zeros(2, 4)
    x1 = torch.ones(2, 4)
    t = torch.tensor([0.25, 0.75])
    x_t, v = FlowMatching.interpolate(x0, x1, t)
    assert torch.allclose(x_t[0], torch.full((4,), 0.25))
    assert torch.allclose(x_t[1], torch.full((4,), 0.75))
    assert torch.allclose(v, torch.ones(2, 4))


def test_training_loss_decreases():
    torch.manual_seed(0)
    cfg = get_config("smoke")
    m = build_model(cfg)
    torch.manual_seed(1)
    x1 = torch.randn(4, 32)  # fixed target batch
    opt = torch.optim.AdamW(m.parameters(), lr=cfg.lr)
    losses = []
    for _ in range(160):
        opt.zero_grad()
        loss = m(x1)
        loss.backward(); opt.step(); losses.append(loss.item())
    first = sum(losses[:20]) / 20
    last = sum(losses[-20:]) / 20
    assert last < first * 0.85


def test_sampling_shape_and_determinism():
    m = build_model(get_config("smoke")).eval()
    x0 = torch.randn(3, 32)
    a = m.sample(3, steps=10, x0=x0.clone())
    b = m.sample(3, steps=10, x0=x0.clone())
    assert a.shape == (3, 32)
    assert torch.allclose(a, b)


def test_velocity_field_learns_mean_flow():
    """Train on fixed target x1=5 -> flow should move x0 toward 5."""
    torch.manual_seed(0)
    m = build_model(get_config("smoke"))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    x1 = torch.full((8, 32), 5.0)
    for _ in range(120):
        opt.zero_grad()
        loss = m(x1)
        loss.backward(); opt.step()
    x0 = torch.zeros(4, 32)
    out = m.sample(4, steps=10, x0=x0)
    assert out.mean() > 2.0


def test_gradients_flow():
    m = build_model(get_config("smoke"))
    loss = m(torch.randn(2, 32))
    loss.backward()
    assert m.velocity.net[0].weight.grad is not None
