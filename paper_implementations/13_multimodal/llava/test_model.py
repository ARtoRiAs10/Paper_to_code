import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import VisionEncoder, Projector, LLaVA, build_model


def test_vision_and_projector_shapes():
    enc = VisionEncoder(32, 8, 3, 16)
    toks = enc(torch.randn(2, 3, 32, 32))
    assert toks.shape == (2, 16, 16)
    proj = Projector(16, 32)
    assert proj(toks).shape == (2, 16, 32)


def test_llava_forward_shape_and_causality():
    torch.manual_seed(0)
    m = build_model(get_config("smoke")).eval()
    imgs = torch.randn(2, 3, 32, 32)
    ids = torch.randint(0, 32, (2, 5))
    with torch.no_grad():
        logits = m(imgs, ids)
        ids2 = ids.clone(); ids2[:, -1] = (ids2[:, -1] + 1) % 32
        logits2 = m(imgs, ids2)
    assert logits.shape == (2, 16 + 5, 32)
    # causal: changing last text token does not affect earlier positions
    assert torch.allclose(logits[:, :-1], logits2[:, :-1], atol=1e-5)
    assert not torch.allclose(logits[:, -1], logits2[:, -1])


def test_image_changes_logits():
    torch.manual_seed(0)
    m = build_model(get_config("smoke")).eval()
    imgs = torch.randn(1, 3, 32, 32)
    ids = torch.randint(0, 32, (1, 4))
    with torch.no_grad():
        a = m(imgs, ids)
        b = m(imgs + 1.5, ids)
    assert not torch.allclose(a, b)


def test_generate_extends_sequence():
    torch.manual_seed(0)
    m = build_model(get_config("smoke")).eval()
    imgs = torch.randn(1, 3, 32, 32)
    ids = torch.randint(0, 32, (1, 4))
    out = m.generate(imgs, ids, max_new_tokens=3)
    assert out.shape == (1, 7)


def test_gradients_flow_to_vision_and_projector():
    m = build_model(get_config("smoke"))
    logits = m(torch.randn(2, 3, 32, 32), torch.randint(0, 32, (2, 4)))
    logits.sum().backward()
    assert m.vision_encoder.patch_embed.weight.grad is not None
    assert m.projector.proj.weight.grad is not None
    assert m.tok_embed.weight.grad is not None
