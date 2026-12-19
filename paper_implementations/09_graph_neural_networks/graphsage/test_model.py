import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import SageConv, GraphSAGE, build_model


def test_mean_aggregation_manual():
    conv = SageConv(4, 8).eval()
    x = torch.randn(3, 4)
    adj = torch.tensor([[0., 1., 1.], [1., 0., 0.], [1., 0., 0.]])
    with torch.no_grad():
        h = conv(x, adj)
        neigh_mean = (x[1] + x[2]) / 2
        expected = conv.norm(torch.relu(conv.w_self(x[0]) + conv.w_neigh(neigh_mean)))
    assert torch.allclose(h[0], expected, atol=1e-6)


def test_isolated_node_zero_neighbour():
    conv = SageConv(4, 8)
    x = torch.randn(2, 4)
    adj = torch.zeros(2, 2)
    out = conv(x, adj)
    assert out.shape == (2, 8)
    assert torch.isfinite(out).all()


def test_model_shape_and_gradients():
    m = build_model(get_config("smoke"))
    x = torch.randn(8, 4, requires_grad=True)
    out = m(x, torch.eye(8))
    assert out.shape == (8, 3)
    out.sum().backward()
    assert x.grad is not None
    assert m.conv1.w_self.weight.grad is not None


def test_overfit_toy_graph():
    torch.manual_seed(0)
    m = build_model(get_config("smoke"))
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    x = torch.randn(8, 4)
    adj = torch.eye(8)
    adj[0, 1] = adj[1, 0] = 1; adj[2, 3] = adj[3, 2] = 1
    y = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1])
    losses = []
    for _ in range(150):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(m(x, adj), y)
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.5
