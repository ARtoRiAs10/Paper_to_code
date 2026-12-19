import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import PatchTST, build_model


def test_num_patches_and_shape():
    m = build_model(get_config("smoke"))
    assert m.num_patches == 4  # (32-8)/8 + 1
    x = torch.randn(4, 32, 1)
    assert m(x).shape == (4, 8, 1)


def test_multivariate_and_multistep_forecast():
    m = PatchTST(seq_len=32, patch_len=8, stride=8, horizon=6)
    x = torch.randn(3, 32, 4)
    assert m(x).shape == (3, 6, 4)


def test_channel_independence():
    torch.manual_seed(0)
    m = PatchTST(seq_len=32, patch_len=8, stride=8, horizon=8).eval()
    x = torch.randn(1, 32, 2)
    with torch.no_grad():
        out = m(x)
    # changing channel 1 should not affect channel 0 forecast
    x2 = x.clone(); x2[0, :, 1] = torch.randn(32)
    with torch.no_grad():
        out2 = m(x2)
    assert torch.allclose(out[0, :, 0], out2[0, :, 0], atol=1e-5)
    assert not torch.allclose(out[0, :, 1], out2[0, :, 1])


def test_overfit_tiny_series():
    torch.manual_seed(0)
    cfg = get_config("smoke")
    m = build_model(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg.lr)
    x = torch.randn(4, 32, 1)
    y = torch.randn(4, 8, 1)
    losses = []
    for _ in range(40):
        opt.zero_grad()
        loss = nn.functional.mse_loss(m(x), y)
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.7


def test_gradients_flow():
    m = build_model(get_config("smoke"))
    m(torch.randn(2, 32, 1)).sum().backward()
    assert m.patch_embed.weight.grad is not None
    assert m.pos_embed.grad is not None
