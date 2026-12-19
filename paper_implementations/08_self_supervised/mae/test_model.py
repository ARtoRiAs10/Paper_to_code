import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import patchify, unpatchify, MAE, build_model


def test_patchify_unpatchify_roundtrip():
    x = torch.randn(2, 3, 32, 32)
    p = patchify(x, 8)
    assert p.shape == (2, 16, 192)
    assert torch.allclose(unpatchify(p, 8, 3, 32, 32), x, atol=1e-6)


def test_mask_ratio_counts():
    m = build_model(get_config("smoke"))
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        loss, pred, mask = m(x, mask_ratio=0.75)
    assert pred.shape == (2, 16, 192)
    assert mask.sum(dim=1).tolist() == [12, 12]
    assert loss.ndim == 0 and loss.item() > 0


def test_reconstruction_shapes():
    m = build_model(get_config("smoke"))
    x = torch.randn(2, 3, 32, 32)
    recon, mask = m.reconstruct(x, mask_ratio=0.5)
    assert recon.shape == x.shape
    assert mask.sum(dim=1).tolist() == [8, 8]


def test_overfit_tiny_batch():
    torch.manual_seed(0)
    cfg = get_config("smoke")
    m = build_model(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    x = torch.rand(4, 3, 32, 32)
    losses = []
    for _ in range(60):
        opt.zero_grad()
        loss, _, _ = m(x, mask_ratio=0.75)
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.7


def test_gradients_flow():
    m = build_model(get_config("smoke"))
    loss, _, _ = m(torch.randn(2, 3, 32, 32))
    loss.backward()
    assert m.patch_embed.weight.grad is not None
    assert m.mask_token.grad is not None
