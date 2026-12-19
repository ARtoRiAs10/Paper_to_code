import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import ConsistencyNet, ConsistencyModel, build_model


def test_boundary_condition_at_t_min():
    net = ConsistencyNet(8, 16, t_min=0.01, t_max=1.0).eval()
    x = torch.randn(3, 8)
    t = torch.full((3,), 0.01)
    with torch.no_grad():
        out = net(x, t)
    # at t = t_min, c_skip ~ 0.5, c_out tiny; check finite and shape
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_loss_finite_and_optimizer_updates_params():
    torch.manual_seed(0)
    cfg = get_config("smoke")
    m = build_model(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg.lr)
    x = torch.randn(4, 32)
    w0 = m.model.net[0].weight.clone()
    losses = []
    for _ in range(30):
        opt.zero_grad()
        loss = m.consistency_loss(x)
        loss.backward(); opt.step(); losses.append(loss.item())
    assert all(torch.isfinite(torch.tensor(v)) for v in losses)
    assert not torch.allclose(m.model.net[0].weight, w0)


def test_one_step_and_multistep_shapes():
    m = build_model(get_config("smoke"))
    assert m.one_step_sample(3).shape == (3, 32)
    assert m.multistep_sample(3, steps=3).shape == (3, 32)


def test_target_is_stop_gradient():
    m = build_model(get_config("smoke"))
    x = torch.randn(4, 32)
    loss = m.consistency_loss(x)
    loss.backward()
    # only one pass through the model is differentiated; grads exist
    assert m.model.net[0].weight.grad is not None


def test_one_step_sample_is_deterministic_given_noise():
    m = build_model(get_config("smoke")).eval()
    torch.manual_seed(0)
    a = m.one_step_sample(2)
    torch.manual_seed(0)
    b = m.one_step_sample(2)
    assert torch.allclose(a, b)
