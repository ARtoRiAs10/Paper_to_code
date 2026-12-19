import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import DuelingQNetwork, build_model


def test_forward_shape():
    m = build_model(get_config("smoke"))
    assert m(torch.randn(5, 4)).shape == (5, 2)


def test_value_advantage_decomposition_identity():
    torch.manual_seed(0)
    m = DuelingQNetwork(4, 3, 16).eval()
    x = torch.randn(4, 4)
    with torch.no_grad():
        v, a = m.decompose(x)
        q = m(x)
        expected = v + a - a.mean(-1, keepdim=True)
    assert torch.allclose(q, expected, atol=1e-6)


def test_advantage_centered():
    torch.manual_seed(0)
    m = DuelingQNetwork(4, 5, 16)
    _, adv = m.decompose(torch.randn(3, 4))
    centered = adv - adv.mean(-1, keepdim=True)
    assert torch.allclose(centered.mean(-1), torch.zeros(3), atol=1e-5)


def test_gradients_flow():
    m = build_model(get_config("smoke"))
    q = m(torch.randn(2, 4))
    q.sum().backward()
    assert m.value_stream[0].weight.grad is not None
    assert m.advantage_stream[0].weight.grad is not None


def test_overfit_toy_q():
    torch.manual_seed(0)
    m = build_model(get_config("smoke"))
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    x = torch.randn(6, 4)
    target = torch.randn(6, 2)
    losses = []
    for _ in range(60):
        opt.zero_grad()
        loss = nn.functional.mse_loss(m(x), target)
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.5
