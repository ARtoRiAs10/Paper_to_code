import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import ViT, PatchEmbed, build_model


def test_patch_embed_tokens():
    pe = PatchEmbed(32, 8, 3, 64)
    assert pe.num_patches == 16
    out = pe(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 16, 64)


def test_forward_shape():
    m = build_model(get_config("smoke"))
    out = m(torch.randn(4, 3, 32, 32))
    assert out.shape == (4, 10)


def test_cls_and_pos_embeddings():
    m = build_model(get_config("smoke"))
    assert m.cls_token.shape == (1, 1, 64)
    assert m.pos_embed.shape == (1, 17, 64)


def test_overfit_tiny_batch():
    torch.manual_seed(0)
    cfg = get_config("smoke")
    m = build_model(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    x = torch.randn(4, 3, 32, 32)
    y = torch.tensor([0, 1, 2, 3])
    losses = []
    for _ in range(40):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(m(x), y)
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_gradients_flow():
    m = build_model(get_config("smoke"))
    loss = m(torch.randn(2, 3, 32, 32)).sum()
    loss.backward()
    assert m.patch_embed.proj.weight.grad is not None
    assert m.cls_token.grad is not None
