import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import Generator, Discriminator, build_model


def test_generator_shape_and_range():
    g = build_model(get_config("smoke"))
    z = torch.randn(4, 32)
    img = g(z)
    assert img.shape == (4, 1, 32, 32)
    assert img.min() >= -1.0 and img.max() <= 1.0


def test_discriminator_shape():
    d = Discriminator()
    out = d(torch.randn(4, 1, 32, 32))
    assert out.shape == (4, 1)


def test_generator_4d_latent_input():
    g = Generator(latent_dim=16, channels=3)
    out = g(torch.randn(2, 16, 1, 1))
    assert out.shape == (2, 3, 32, 32)


def test_gradients_flow_both():
    g = build_model(get_config("smoke"))
    d = Discriminator()
    z = torch.randn(2, 32)
    img = g(z)
    score = d(img)
    score.mean().backward()
    assert g.net[0].weight.grad is not None
    assert d.net[0].weight.grad is not None


def test_latent_interpolation_continuity():
    torch.manual_seed(0)
    g = build_model(get_config("smoke")).eval()
    z1, z2 = torch.randn(1, 32), torch.randn(1, 32)
    with torch.no_grad():
        a = g(z1)
        b = g(0.5 * z1 + 0.5 * z2)
        c = g(z2)
    d_mid = (a - b).abs().mean() + (b - c).abs().mean()
    d_full = (a - c).abs().mean()
    assert d_mid >= d_full - 1e-6
