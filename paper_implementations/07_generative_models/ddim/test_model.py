import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import DDIM, build_model


def test_schedule_and_q_sample():
    m = build_model(get_config("smoke"))
    assert torch.all(m.alphas_cumprod[:-1] > m.alphas_cumprod[1:])
    x0 = torch.ones(2, 64)
    t = torch.tensor([0, 3])
    out = m.q_sample(x0, t, torch.zeros(2, 64))
    expected = torch.sqrt(m.alphas_cumprod[t]).view(-1, 1) * x0
    assert torch.allclose(out, expected, atol=1e-5)


def test_ddim_sample_shape():
    m = build_model(get_config("smoke"))
    out = m.ddim_sample(3, steps=5)
    assert out.shape == (3, 1, 8, 8)
    assert torch.isfinite(out).all()


def test_ddim_eta0_is_deterministic():
    torch.manual_seed(0)
    m = build_model(get_config("smoke")).eval()
    x = torch.randn(2, 64)
    a = m.ddim_sample(2, steps=4, eta=0.0, x=x.clone())
    b = m.ddim_sample(2, steps=4, eta=0.0, x=x.clone())
    assert torch.allclose(a, b)


def test_ddim_eta1_is_stochastic():
    torch.manual_seed(0)
    m = build_model(get_config("smoke")).eval()
    a = m.ddim_sample(2, steps=4, eta=1.0)
    b = m.ddim_sample(2, steps=4, eta=1.0)
    assert not torch.allclose(a, b)


def test_ddim_steps_fewer_than_timesteps():
    m = build_model(get_config("smoke"))
    for steps in [2, 5, 10]:
        assert m.ddim_sample(1, steps=steps).shape == (1, 1, 8, 8)


def test_training_loss_decreases():
    torch.manual_seed(0)
    cfg = get_config("smoke")
    m = build_model(cfg)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    x = torch.rand(4, 1, 8, 8)
    losses = []
    for _ in range(60):
        opt.zero_grad()
        loss = m(x)
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0]
