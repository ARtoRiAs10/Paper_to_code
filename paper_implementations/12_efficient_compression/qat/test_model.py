import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import fake_quantize, QATLinear, QATMLP, build_model


def test_fake_quant_levels_bounded():
    torch.manual_seed(0)
    x = torch.randn(100)
    q = fake_quantize(x, bits=4)
    levels = torch.unique(q)
    assert len(levels) <= (2 ** 4)
    assert torch.isfinite(q).all()


def test_quantization_error_bounded():
    torch.manual_seed(0)
    x = torch.randn(50)
    bits = 8
    q = fake_quantize(x, bits=bits)
    qmax = 2 ** (bits - 1) - 1
    scale = x.abs().max() / qmax
    assert (x - q).abs().max().item() <= scale / 2 + 1e-5


def test_straight_through_gradient_is_identity():
    x = torch.randn(10, requires_grad=True)
    q = fake_quantize(x, bits=4)
    q.sum().backward()
    assert torch.allclose(x.grad, torch.ones(10), atol=1e-6)


def test_qat_linear_shape_and_gradients():
    layer = QATLinear(8, 4, bits=4)
    x = torch.randn(3, 8, requires_grad=True)
    out = layer(x)
    assert out.shape == (3, 4)
    out.sum().backward()
    assert x.grad is not None
    assert layer.linear.weight.grad is not None
    assert torch.isfinite(layer.linear.weight.grad).all()


def test_qat_training_reduces_loss():
    torch.manual_seed(0)
    cfg = get_config("smoke")
    m = build_model(cfg)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    x = torch.randn(8, 8)
    y = torch.randint(0, 4, (8,))
    losses = []
    for _ in range(80):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(m(x), y)
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.5
