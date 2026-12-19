import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import ConvNeXtBlock, ConvNeXt, build_model


def test_block_shape_and_residual():
    blk = ConvNeXtBlock(16)
    x = torch.randn(2, 16, 8, 8)
    out = blk(x)
    assert out.shape == x.shape
    assert not torch.allclose(out, x)


def test_forward_shape():
    m = build_model(get_config("smoke"))
    assert m(torch.randn(4, 3, 32, 32)).shape == (4, 10)


def test_layer_scale_starts_near_zero():
    blk = ConvNeXtBlock(8, layer_scale_init=1e-6)
    assert torch.allclose(blk.gamma, torch.full((8,), 1e-6))
    x = torch.randn(2, 8, 8, 8)
    # block is nearly identity at init
    assert torch.allclose(blk(x), x, atol=1e-3)


def test_depthwise_groups():
    blk = ConvNeXtBlock(16)
    assert blk.dwconv.groups == 16
    assert blk.dwconv.kernel_size == (7, 7)


def test_gradients_flow():
    m = build_model(get_config("smoke"))
    m(torch.randn(2, 3, 32, 32)).sum().backward()
    assert m.stem_conv.weight.grad is not None
    assert m.head.weight.grad is not None
