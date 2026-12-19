import sys
from pathlib import Path
import math
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import prob_sparse_attention, InformerLayer, Informer, build_model


def test_probsparse_shape_and_selected_count():
    torch.manual_seed(0)
    q = torch.randn(2, 2, 10, 8)
    k = torch.randn(2, 2, 10, 8)
    v = torch.randn(2, 2, 10, 8)
    out, top_idx, u = prob_sparse_attention(q, k, v, factor=5.0)
    expected_u = min(10, max(1, int(math.ceil(5.0 * math.log(10)))))
    assert out.shape == q.shape
    assert top_idx.shape == (2, 2, expected_u)
    assert u == expected_u
    assert torch.isfinite(out).all()


def test_probsparse_non_selected_queries_get_mean_value():
    torch.manual_seed(0)
    q = torch.randn(1, 1, 8, 4)
    k = torch.randn(1, 1, 8, 4)
    v = torch.randn(1, 1, 8, 4)
    out, top_idx, u = prob_sparse_attention(q, k, v, factor=1.0)
    selected = set(top_idx[0, 0].tolist())
    mean_v = v.mean(dim=2, keepdim=True)[0, 0, 0]
    for i in range(8):
        if i not in selected:
            assert torch.allclose(out[0, 0, i], mean_v, atol=1e-6)


def test_informer_forward_and_overfit():
    torch.manual_seed(0)
    cfg = get_config("smoke")
    m = build_model(cfg)
    x = torch.randn(4, 32)
    y = torch.randn(4, 8)
    assert m(x).shape == (4, 8)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg.lr)
    losses = []
    for _ in range(60):
        opt.zero_grad()
        loss = nn.functional.mse_loss(m(x), y)
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.7


def test_gradients_flow():
    m = build_model(get_config("smoke"))
    m(torch.randn(2, 32)).sum().backward()
    assert m.value_proj.weight.grad is not None
    assert m.layers[0].qkv.weight.grad is not None
