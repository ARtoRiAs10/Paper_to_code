"""Tests for GPT-mini."""
import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import GPTMini, build_model


def test_forward_shape_and_loss():
    m = build_model(get_config("smoke"))
    x = torch.randint(0, 64, (2, 16))
    logits, loss = m(x, targets=x)
    assert logits.shape == (2, 16, 64)
    assert loss.ndim == 0


def test_causality():
    torch.manual_seed(0)
    m = build_model(get_config("smoke")).eval()
    x = torch.randint(0, 64, (1, 10))
    with torch.no_grad():
        a, _ = m(x)
        x2 = x.clone(); x2[0, -1] = (x2[0, -1] + 1) % 64
        b, _ = m(x2)
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-5)


def test_generation():
    torch.manual_seed(0)
    m = build_model(get_config("smoke")).eval()
    prompt = torch.randint(0, 64, (1, 4))
    out = m.generate(prompt, max_new_tokens=6)
    assert out.shape == (1, 10)


def test_overfit_tiny_sequence():
    torch.manual_seed(0)
    cfg = get_config("smoke")
    m = build_model(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg.lr)
    x = torch.randint(0, 64, (2, 12))
    targets = torch.randint(0, 64, (2, 12))
    losses = []
    for _ in range(60):
        opt.zero_grad()
        _, loss = m(x, targets=targets)
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.5


def test_weight_tying():
    m = build_model(get_config("smoke"))
    assert m.head.weight is m.tok_emb.weight


def test_gradients_flow():
    m = build_model(get_config("smoke"))
    x = torch.randint(0, 64, (2, 8))
    _, loss = m(x, targets=x)
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None, name
        assert not torch.isnan(p.grad).any(), name
