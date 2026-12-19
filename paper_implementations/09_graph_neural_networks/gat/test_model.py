import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import GAT, GATLayer, build_model


def test_layer_shape_and_attention_normalised():
    layer = GATLayer(4, 8)
    x = torch.randn(5, 4)
    adj = torch.tensor([[0., 1., 0., 0., 0.], [1., 0., 1., 0., 0.],
                        [0., 1., 0., 0., 0.], [0., 0., 0., 0., 1.],
                        [0., 0., 0., 1., 0.]])
    out, alpha = layer(x, adj)
    assert out.shape == (5, 8)
    assert torch.allclose(alpha.sum(-1), torch.ones(5), atol=1e-5)
    # non-neighbours (excluding self) have zero attention
    assert alpha[0, 2:].abs().max() < 1e-6


def test_model_forward_and_attention():
    m = build_model(get_config("smoke"))
    out, alpha = m(torch.randn(8, 4), torch.eye(8))
    assert out.shape == (8, 3)
    assert alpha.shape == (8, 8)
    assert torch.allclose(alpha.sum(-1), torch.ones(8), atol=1e-5)


def test_gradients_flow():
    m = build_model(get_config("smoke"))
    x = torch.randn(6, 4)
    out = m.predict(x, torch.eye(6))
    out.sum().backward()
    assert m.layer1.W.weight.grad is not None
    assert m.layer1.attn_l.weight.grad is not None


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
        loss = nn.functional.cross_entropy(m.predict(x, adj), y)
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.5
