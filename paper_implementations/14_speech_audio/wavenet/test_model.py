import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import CausalConv1d, WaveNetBlock, WaveNet, build_model


def test_causal_conv_exact_shape_and_causality():
    conv = CausalConv1d(1, 1, kernel_size=3, dilation=2)
    x = torch.randn(1, 1, 10)
    y = conv(x)
    assert y.shape == x.shape
    x2 = x.clone(); x2[:, :, -1] += 10.0
    y2 = conv(x2)
    assert torch.allclose(y[:, :, :-1], y2[:, :, :-1], atol=1e-6)
    assert not torch.allclose(y[:, :, -1], y2[:, :, -1])


def test_wavenet_causality_all_blocks():
    torch.manual_seed(0)
    m = build_model(get_config("smoke")).eval()
    x = torch.randn(1, 1, 24)
    with torch.no_grad():
        y = m(x)
        x2 = x.clone(); x2[:, :, -1] += 5.0
        y2 = m(x2)
    assert torch.allclose(y[:, :, :-1], y2[:, :, :-1], atol=1e-5)
    assert not torch.allclose(y[:, :, -1], y2[:, :, -1])


def test_forward_shape_and_receptive_field():
    m = build_model(get_config("smoke"))
    x = torch.randn(2, 1, 32)
    assert m(x).shape == (2, 1, 32)
    # 1 + sum((2-1)*d) over dilations 1,2,4,8,1,2,4,8 = 1 + 30 = 31
    assert m.receptive_field == 31


def test_gradients_flow():
    m = build_model(get_config("smoke"))
    m(torch.randn(2, 1, 16)).sum().backward()
    assert m.input_conv.weight.grad is not None
    assert m.blocks[0].conv.conv.weight.grad is not None
