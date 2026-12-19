"""Tests for LayerNorm / RMSNorm."""
import sys
from pathlib import Path
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import LayerNorm, RMSNorm, NormBlock, build_model


def test_layernorm_shape_and_stats():
    ln = LayerNorm(64)
    x = torch.randn(4, 10, 64) * 5 + 3
    y = ln(x)
    assert y.shape == x.shape
    assert torch.allclose(y.mean(-1), torch.zeros(4, 10), atol=1e-5)
    assert torch.allclose(y.var(-1, unbiased=False), torch.ones(4, 10), atol=1e-4)


def test_layernorm_matches_torch():
    torch.manual_seed(0)
    ln = LayerNorm(32)
    ref = torch.nn.LayerNorm(32)
    ref.load_state_dict(ln.state_dict())
    x = torch.randn(2, 5, 32)
    assert torch.allclose(ln(x), ref(x), atol=1e-6)


def test_rmsnorm_formula():
    rn = RMSNorm(64)
    x = torch.randn(2, 8, 64)
    expected = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + rn.eps)
    assert torch.allclose(rn(x), expected, atol=1e-6)


def test_rmsnorm_no_bias():
    rn = RMSNorm(32)
    names = [n for n, _ in rn.named_parameters()]
    assert names == ["weight"]


def test_learnable_parameters_change_output():
    ln = LayerNorm(16)
    x = torch.randn(2, 16)
    y1 = ln(x)
    with torch.no_grad():
        ln.weight.fill_(2.0)
        ln.bias.fill_(0.5)
    y2 = ln(x)
    assert not torch.allclose(y1, y2)
    assert torch.allclose(y2, y1 * 2.0 + 0.5, atol=1e-5)


def test_gradients_flow():
    block = build_model(get_config("smoke"))
    x = torch.randint(0, 16, (2, 6))
    loss = block(x).pow(2).mean()
    loss.backward()
    for name, p in block.named_parameters():
        if p.grad is not None:
            assert not torch.isnan(p.grad).any()
    assert block.norm2.weight.grad is not None


def test_norm_variants_build():
    for norm in ["layernorm", "rmsnorm"]:
        m = NormBlock(dim=16, hidden=32, norm=norm)
        assert m(torch.randint(0, 16, (2, 5))).shape == (2, 5, 16)
