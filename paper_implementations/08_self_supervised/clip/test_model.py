import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import CLIP, build_model


def test_embeddings_normalized():
    m = build_model(get_config("smoke"))
    img = m.encode_image(torch.randn(3, 3, 16, 16))
    txt = m.encode_text(torch.randint(0, 64, (3, 5)))
    assert img.shape == (3, 32) and txt.shape == (3, 32)
    assert torch.allclose(img.norm(dim=-1), torch.ones(3), atol=1e-5)
    assert torch.allclose(txt.norm(dim=-1), torch.ones(3), atol=1e-5)


def test_logits_shapes_and_symmetry():
    m = build_model(get_config("smoke"))
    images = torch.randn(4, 3, 16, 16)
    tokens = torch.randint(0, 64, (4, 5))
    li, lt = m(images, tokens)
    assert li.shape == (4, 4) and lt.shape == (4, 4)
    assert torch.allclose(li.t(), lt, atol=1e-5)


def test_contrastive_loss_finite_and_differentiable():
    m = build_model(get_config("smoke"))
    loss, _ = m.contrastive_loss(torch.randn(4, 3, 16, 16), torch.randint(0, 64, (4, 5)))
    assert torch.isfinite(loss)
    loss.backward()
    assert m.image_encoder.net[0].weight.grad is not None
    assert m.text_encoder.emb.weight.grad is not None


def test_overfit_paired_batch():
    torch.manual_seed(0)
    cfg = get_config("smoke")
    m = build_model(cfg)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    images = torch.randn(4, 3, 16, 16)
    tokens = torch.randint(0, 64, (4, 5))
    losses = []
    for _ in range(60):
        opt.zero_grad()
        loss, _ = m.contrastive_loss(images, tokens)
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_zero_shot_classify_shape():
    m = build_model(get_config("smoke"))
    images = torch.randn(3, 3, 16, 16)
    class_tokens = torch.randint(0, 64, (5, 4))
    preds = m.zero_shot_classify(images, class_tokens)
    assert preds.shape == (3,)
    assert preds.min() >= 0 and preds.max() < 5
