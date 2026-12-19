import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import VAE, build_model


def test_forward_shapes():
    m = build_model(get_config("smoke"))
    x = torch.rand(4, 1, 28, 28)
    recon, mu, logvar = m(x)
    assert recon.shape == x.shape
    assert mu.shape == (4, 16) and logvar.shape == (4, 16)
    assert recon.min() >= 0 and recon.max() <= 1


def test_kl_nonnegative():
    m = build_model(get_config("smoke"))
    x = torch.rand(8, 1, 28, 28)
    _, stats = m.loss(x)
    assert stats["kl"] >= 0


def test_reparameterization_gradients():
    m = build_model(get_config("smoke"))
    x = torch.rand(4, 1, 28, 28)
    loss, _ = m.loss(x)
    loss.backward()
    assert m.fc_mu.weight.grad is not None
    assert not torch.isnan(m.fc_mu.weight.grad).any()


def test_sample_shape():
    m = build_model(get_config("smoke"))
    samples = m.sample(5)
    assert samples.shape == (5, 1, 28, 28)


def test_overfit_tiny_batch():
    torch.manual_seed(0)
    cfg = get_config("smoke")
    m = build_model(cfg)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    x = torch.zeros(4, 1, 28, 28)
    x[:, :, 8:20, 8:20] = 1.0  # simple structured image
    losses = []
    for _ in range(80):
        opt.zero_grad()
        loss, _ = m.loss(x)
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.3


def test_reconstruct_shape():
    m = build_model(get_config("smoke"))
    x = torch.rand(3, 1, 28, 28)
    assert m.reconstruct(x).shape == x.shape
