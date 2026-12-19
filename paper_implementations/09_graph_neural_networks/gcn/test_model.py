import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import GCN, GCNLayer, normalize_adj, build_model


def test_normalize_adj():
    adj = torch.tensor([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]])
    a_norm = normalize_adj(adj)
    assert a_norm.shape == (3, 3)
    assert torch.allclose(a_norm, a_norm.t(), atol=1e-6)
    # row sums bounded (normalised)
    assert a_norm.sum(-1).max() < 2.0


def test_layer_and_model_shapes():
    layer = GCNLayer(4, 8)
    x = torch.randn(5, 4)
    adj = torch.eye(5)
    assert layer(x, normalize_adj(adj)).shape == (5, 8)
    m = build_model(get_config("smoke"))
    assert m(torch.randn(8, 4), torch.eye(8)).shape == (8, 3)


def test_gradients_flow():
    m = build_model(get_config("smoke"))
    x = torch.randn(6, 4, requires_grad=True)
    adj = torch.eye(6)
    m(x, adj).sum().backward()
    assert x.grad is not None
    assert m.layer1.linear.weight.grad is not None


def test_overfit_toy_graph():
    torch.manual_seed(0)
    cfg = get_config("smoke")
    m = build_model(cfg)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    x = torch.randn(8, 4)
    adj = torch.eye(8)
    adj[0, 1] = adj[1, 0] = 1
    adj[2, 3] = adj[3, 2] = 1
    y = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1])
    losses = []
    for _ in range(150):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(m(x, adj), y)
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.5
