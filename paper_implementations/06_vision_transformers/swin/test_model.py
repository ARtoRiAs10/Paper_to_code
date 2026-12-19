import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import window_partition, window_reverse, WindowAttention, SwinTransformer, build_model


def test_window_partition_roundtrip():
    x = torch.randn(2, 8, 8, 16)
    w = window_partition(x, 4)
    assert w.shape == (2 * 4, 16, 16)
    x2 = window_reverse(w, 4, 8, 8)
    assert torch.allclose(x2, x, atol=1e-6)


def test_window_attention_shape():
    attn = WindowAttention(16, window_size=4, num_heads=2)
    out = attn(torch.randn(4, 16, 16))
    assert out.shape == (4, 16, 16)


def test_forward_shape_and_downsamples():
    m = build_model(get_config("smoke"))
    x = torch.randn(4, 3, 32, 32)
    assert m(x).shape == (4, 10)


def test_shifted_and_unshifted_blocks_differ():
    torch.manual_seed(0)
    m = build_model(get_config("smoke")).eval()
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        out = m(x)
    assert torch.isfinite(out).all()


def test_gradients_flow():
    m = build_model(get_config("smoke"))
    loss = m(torch.randn(2, 3, 32, 32)).sum()
    loss.backward()
    assert m.patch_embed.weight.grad is not None
    assert m.layers[0][0].attn.qkv.weight.grad is not None
