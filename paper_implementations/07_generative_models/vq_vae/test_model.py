import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import VectorQuantizer, VQVAE, build_model


def test_quantizer_shapes_and_indices():
    q = VectorQuantizer(16, 8)
    z = torch.randn(5, 8)
    quantized, indices, loss = q(z)
    assert quantized.shape == (5, 8)
    assert indices.shape == (5,)
    assert indices.min() >= 0 and indices.max() < 16
    assert loss.item() >= 0


def test_straight_through_gradient():
    q = VectorQuantizer(8, 4)
    z = torch.randn(3, 4, requires_grad=True)
    quantized, _, _ = q(z)
    quantized.sum().backward()
    assert z.grad is not None
    assert torch.allclose(z.grad, torch.ones_like(z), atol=1e-5)


def test_nearest_neighbor_is_correct():
    q = VectorQuantizer(3, 2)
    with torch.no_grad():
        q.embedding.weight.copy_(torch.tensor([[1., 0.], [0., 1.], [-1., -1.]]))
    _, idx, _ = q(torch.tensor([[0.9, 0.1], [-0.9, -0.9]]))
    assert idx.tolist() == [0, 2]


def test_vqvae_forward_and_loss():
    m = build_model(get_config("smoke"))
    x = torch.rand(4, 1, 8, 8)
    recon, loss, stats, idx = m(x)
    assert recon.shape == x.shape
    assert loss.ndim == 0 and loss.item() > 0
    assert "recon" in stats and "vq" in stats
    assert idx.shape == (4,)


def test_vqvae_gradients():
    m = build_model(get_config("smoke"))
    x = torch.rand(2, 1, 8, 8)
    _, loss, _, _ = m(x)
    loss.backward()
    assert m.encoder[0].weight.grad is not None
    assert m.quantizer.embedding.weight.grad is not None


def test_encode_shape():
    m = build_model(get_config("smoke"))
    assert m.encode(torch.rand(3, 1, 8, 8)).shape == (3,)
