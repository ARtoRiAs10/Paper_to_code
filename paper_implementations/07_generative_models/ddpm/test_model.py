import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import DDPM, build_model, linear_beta_schedule, timestep_embedding


def test_schedule_monotonic():
    betas = linear_beta_schedule(20)
    assert betas[0] < betas[-1]
    m = build_model(get_config("smoke"))
    assert torch.all(m.alphas_cumprod[:-1] > m.alphas_cumprod[1:])


def test_timestep_embedding_shape():
    t = torch.tensor([0, 3, 7])
    emb = timestep_embedding(t, 16)
    assert emb.shape == (3, 16)
    assert emb.abs().sum() > 0


def test_q_sample_closed_form():
    m = build_model(get_config("smoke"))
    x0 = torch.ones(2, 64)
    noise = torch.zeros(2, 64)
    t = torch.tensor([0, 5])
    x_t = m.q_sample(x0, t, noise)
    expected = m.sqrt_alphas_cumprod[t].view(-1, 1) * x0
    assert torch.allclose(x_t, expected, atol=1e-5)


def test_training_loss_decreases():
    torch.manual_seed(0)
    cfg = get_config("smoke")
    m = build_model(cfg)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    x = torch.rand(4, 1, 8, 8)
    losses = []
    for _ in range(80):
        opt.zero_grad()
        loss = m(x)
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_sample_shape():
    m = build_model(get_config("smoke"))
    out = m.sample(3)
    assert out.shape == (3, 1, 8, 8)
    assert torch.isfinite(out).all()


def test_gradients_flow():
    m = build_model(get_config("smoke"))
    loss = m(torch.rand(2, 1, 8, 8))
    loss.backward()
    assert m.denoiser.net[0].weight.grad is not None
