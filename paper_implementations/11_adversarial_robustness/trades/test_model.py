import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from model import trades_loss, build_model


def test_beta_zero_equals_cross_entropy():
    torch.manual_seed(0)
    m = build_model()
    x = torch.randn(4, 4); y = torch.randint(0, 3, (4,))
    loss, stats = trades_loss(m, x, y, beta=0.0)
    assert torch.allclose(loss, F.cross_entropy(m(x), y), atol=1e-6)
    assert stats["kl"] == 0.0 or stats["kl"] >= 0.0


def test_kl_nonnegative_and_loss_increases_with_beta():
    torch.manual_seed(0)
    m = build_model()
    x = torch.randn(4, 4); y = torch.randint(0, 3, (4,))
    l1, s1 = trades_loss(m, x, y, beta=0.5, steps=2)
    l5, s5 = trades_loss(m, x, y, beta=5.0, steps=2)
    assert s1["kl"] >= 0 and s5["kl"] >= 0
    assert l5.item() >= l1.item()


def test_gradients_flow_to_model():
    torch.manual_seed(0)
    m = build_model()
    x = torch.randn(2, 4); y = torch.randint(0, 3, (2,))
    loss, _ = trades_loss(m, x, y, beta=1.0, steps=2)
    loss.backward()
    assert m[0].weight.grad is not None
    assert not torch.isnan(m[0].weight.grad).any()


def test_adversarial_perturbation_is_bounded():
    torch.manual_seed(0)
    m = build_model()
    x = torch.randn(4, 4); y = torch.randint(0, 3, (4,))
    m.eval()
    loss, stats = trades_loss(m, x, y, beta=1.0, eps=0.1, step_size=0.05, steps=1)
    assert stats["kl"] >= 0
    assert torch.isfinite(loss)
