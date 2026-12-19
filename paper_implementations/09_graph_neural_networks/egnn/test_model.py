import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import EGNNLayer, EGNN, build_model


def make_data(seed=0):
    torch.manual_seed(seed)
    B, N, F = 2, 5, 4
    h = torch.randn(B, N, F)
    x = torch.randn(B, N, 3)
    adj = torch.ones(B, N, N)
    adj[:, 0, 1] = adj[:, 1, 0] = 0  # one missing edge
    return h, x, adj


def test_shapes_and_gradients():
    m = build_model(get_config("smoke"))
    h, x, adj = make_data()
    h.requires_grad_(True); x.requires_grad_(True)
    out, hn, xn = m(h, x, adj)
    assert out.shape == (2, 5, 1)
    assert hn.shape == (2, 5, 16)
    assert xn.shape == (2, 5, 3)
    out.sum().backward()
    assert h.grad is not None and x.grad is not None


def test_translation_equivariance():
    torch.manual_seed(0)
    layer = EGNNLayer(4, 16).eval()
    h, x, adj = make_data()
    B = h.shape[0]
    t = torch.randn(B, 1, 3)
    with torch.no_grad():
        h1, x1 = layer(h, x, adj)
        h2, x2 = layer(h, x + t, adj)
    assert torch.allclose(h1, h2, atol=1e-5)                # features invariant
    assert torch.allclose(x2, x1 + t, atol=1e-5)            # coords equivariant


def test_rotation_equivariance():
    torch.manual_seed(0)
    layer = EGNNLayer(4, 16).eval()
    h, x, adj = make_data()
    # random orthogonal rotation matrix
    A = torch.randn(3, 3, dtype=torch.float64)
    Q, _ = torch.linalg.qr(A)
    Q = Q.float()
    with torch.no_grad():
        h1, x1 = layer(h, x, adj)
        h2, x2 = layer(h, x @ Q.t(), adj)
    assert torch.allclose(h1, h2, atol=1e-4)
    assert torch.allclose(x2, x1 @ Q.t(), atol=1e-4)


def test_permutation_equivariance():
    torch.manual_seed(0)
    layer = EGNNLayer(4, 16).eval()
    h, x, adj = make_data()
    perm = torch.tensor([2, 0, 4, 1, 3])
    with torch.no_grad():
        h1, x1 = layer(h, x, adj)
        h2, x2 = layer(h[:, perm], x[:, perm], adj[:, perm][:, :, perm])
    assert torch.allclose(h1[:, perm], h2, atol=1e-5)
    assert torch.allclose(x1[:, perm], x2, atol=1e-5)


def test_output_is_invariant_to_rotation():
    torch.manual_seed(0)
    m = build_model(get_config("smoke")).eval()
    h, x, adj = make_data()
    Q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    Q = Q.float()
    with torch.no_grad():
        o1, _, _ = m(h, x, adj)
        o2, _, _ = m(h, x @ Q.t(), adj)
    assert torch.allclose(o1, o2, atol=1e-4)
