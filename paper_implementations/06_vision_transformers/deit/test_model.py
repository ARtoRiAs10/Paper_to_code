import sys
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import DeiT, deit_loss, build_model


def test_forward_shape_and_tokens():
    m = build_model(get_config("smoke"))
    x = torch.randn(4, 3, 32, 32)
    assert m(x).shape == (4, 10)
    cls_l, dist_l = m(x, return_tokens=True)
    assert cls_l.shape == (4, 10) and dist_l.shape == (4, 10)


def test_distillation_tokens_are_separate():
    m = build_model(get_config("smoke"))
    assert m.cls_token.shape == (1, 1, 64)
    assert m.dist_token.shape == (1, 1, 64)
    assert not torch.allclose(m.cls_token, m.dist_token)


def test_hard_distillation_loss_manual():
    cls_l = torch.randn(3, 5); dist_l = torch.randn(3, 5)
    y = torch.tensor([0, 1, 2])
    expected = 0.5 * (F.cross_entropy(cls_l, y) + F.cross_entropy(dist_l, y))
    assert torch.allclose(deit_loss(cls_l, dist_l, y), expected, atol=1e-6)


def test_soft_distillation_with_teacher():
    torch.manual_seed(0)
    cls_l = torch.randn(3, 5); dist_l = torch.randn(3, 5)
    y = torch.tensor([0, 1, 2])
    teacher = torch.randn(3, 5)
    loss = deit_loss(cls_l, dist_l, y, alpha=0.5, teacher_logits=teacher)
    assert torch.isfinite(loss) and loss.item() > 0


def test_gradients_flow():
    m = build_model(get_config("smoke"))
    cls_l, dist_l = m(torch.randn(2, 3, 32, 32), return_tokens=True)
    loss = deit_loss(cls_l, dist_l, torch.tensor([1, 2]))
    loss.backward()
    assert m.head.weight.grad is not None
    assert m.dist_head.weight.grad is not None
