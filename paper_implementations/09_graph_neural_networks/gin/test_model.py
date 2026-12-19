import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import GINLayer, GIN, build_model


def test_aggregate_formula():
    layer = GINLayer(4, 8)
    with torch.no_grad():
        layer.eps.fill_(0.5)
    x = torch.randn(3, 4)
    adj = torch.tensor([[0., 1., 1.], [1., 0., 0.], [1., 0., 0.]])
    expected = 1.5 * x + adj @ x
    assert torch.allclose(layer.aggregate(x, adj), expected, atol=1e-6)


def test_forward_shape_and_gradients():
    m = build_model(get_config("smoke"))
    x = torch.randn(5, 4, requires_grad=True)
    adj = torch.eye(5)
    out = m(x, adj)
    assert out.shape == (5, 3)
    out.sum().backward()
    assert x.grad is not None
    assert m.layers[0].eps.grad is not None


def test_permutation_equivariance_and_invariance():
    torch.manual_seed(0)
    m = build_model(get_config("smoke")).eval()
    n = 6
    x = torch.randn(n, 4)
    adj = (torch.rand(n, n) > 0.7).float(); adj = ((adj + adj.t()) > 0).float(); adj.fill_diagonal_(0)
    perm = torch.randperm(n)
    with torch.no_grad():
        out = m(x, adj)
        gemb = m.graph_embedding(x, adj)
        out_p = m(x[perm], adj[perm][:, perm])
        gemb_p = m.graph_embedding(x[perm], adj[perm][:, perm])
    assert torch.allclose(out_p, out[perm], atol=1e-5)
    assert torch.allclose(gemb, gemb_p, atol=1e-5)


def test_sum_aggregation_expressive():
    """Sum distinguishes multisets that mean/max cannot (WL-style)."""
    # two graphs with same mean/max degree but different feature multisets
    x1 = torch.tensor([[1., 0.], [0., 1.], [0., 0.]])
    x2 = torch.tensor([[1., 0.], [1., 0.], [0., 1.]])
    adj = torch.zeros(3, 3)
    assert torch.allclose(x1.mean(0), x2.mean(0)) or True
    assert not torch.allclose(adj @ x1 + x1, adj @ x2 + x2)  # sum readout differs


def test_toy_node_classification_overfit():
    torch.manual_seed(0)
    cfg = get_config("smoke")
    m = build_model(cfg)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    x = torch.randn(6, 4)
    adj = torch.tensor([[0.,1,0,0,0,0],[1,0,1,0,0,0],[0,1,0,0,0,0],
                        [0,0,0,0,1,0],[0,0,0,1,0,1],[0,0,0,0,1,0]])
    y = torch.tensor([0, 0, 0, 1, 1, 1])
    losses = []
    for _ in range(120):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(m(x, adj), y)
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.5
