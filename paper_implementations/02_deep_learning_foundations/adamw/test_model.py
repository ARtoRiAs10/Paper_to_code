"""Tests for Adam / AdamW."""
import sys
from pathlib import Path
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import Adam, AdamW, build_model, TinyMLP


def test_adam_step_matches_torch_adam():
    torch.manual_seed(0)
    p1 = torch.nn.Parameter(torch.randn(32))
    p2 = torch.nn.Parameter(p1.detach().clone())
    opt1 = Adam([p1], lr=1e-2)
    opt2 = torch.optim.Adam([p2], lr=1e-2)
    for _ in range(5):
        g = torch.randn(32)
        p1.grad = g.clone(); p2.grad = g.clone()
        opt1.step(); opt2.step()
    assert torch.allclose(p1, p2, atol=1e-6)


def test_adamw_step_matches_torch_adamw():
    torch.manual_seed(0)
    p1 = torch.nn.Parameter(torch.randn(32))
    p2 = torch.nn.Parameter(p1.detach().clone())
    opt1 = AdamW([p1], lr=1e-2, weight_decay=0.1)
    opt2 = torch.optim.AdamW([p2], lr=1e-2, weight_decay=0.1)
    for _ in range(5):
        g = torch.randn(32)
        p1.grad = g.clone(); p2.grad = g.clone()
        opt1.step(); opt2.step()
    assert torch.allclose(p1, p2, atol=1e-6)


def test_adamw_decoupled_weight_decay():
    """With zero gradient AdamW applies pure multiplicative decay lr*wd."""
    p_w = torch.nn.Parameter(torch.ones(4))
    p_a = torch.nn.Parameter(torch.ones(4))
    ow = AdamW([p_w], lr=0.1, weight_decay=0.5)
    oa = Adam([p_a], lr=0.1, weight_decay=0.5)
    p_w.grad = torch.zeros(4); p_a.grad = torch.zeros(4)
    ow.step(); oa.step()
    assert torch.allclose(p_w, torch.full((4,), 0.95), atol=1e-6)
    assert not torch.allclose(p_w, p_a)


def test_first_step_bias_correction_magnitude():
    p = torch.nn.Parameter(torch.tensor([1.0]))
    opt = Adam([p], lr=0.1)
    p.grad = torch.tensor([1.0])
    opt.step()
    # first step with m_hat=g, v_hat=g^2 => update ≈ lr
    assert abs(p.item() - 0.9) < 1e-4


def test_optimizer_converges_on_quadratic():
    torch.manual_seed(0)
    x = torch.nn.Parameter(torch.tensor([3.0, -2.0]))
    opt = AdamW([x], lr=0.1, weight_decay=0.0)
    for _ in range(200):
        opt.zero_grad()
        loss = (x ** 2).sum()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05


def test_build_model_forward_and_step():
    cfg = get_config("smoke")
    model = build_model(cfg)
    x = torch.randn(cfg.batch_size, 32)
    y = torch.randint(0, 10, (cfg.batch_size,))
    opt = AdamW(model.parameters(), lr=cfg.lr)
    loss0 = torch.nn.functional.cross_entropy(model(x), y)
    opt.zero_grad(); loss0.backward(); opt.step()
    assert isinstance(model, TinyMLP)
    assert loss0.ndim == 0
