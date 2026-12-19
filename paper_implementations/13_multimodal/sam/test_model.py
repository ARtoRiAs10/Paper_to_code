import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import SAM, PatchImageEncoder, PromptEncoder, build_model


def data():
    torch.manual_seed(0)
    imgs = torch.randn(2, 3, 16, 16)
    pts = torch.rand(2, 3, 2) * 16
    labs = torch.tensor([[1, 0, 0], [1, 0, 0]])
    return imgs, pts, labs


def test_encoder_and_prompt_shapes():
    enc = PatchImageEncoder(16, 4, 3, 16)
    assert enc(torch.randn(2, 3, 16, 16)).shape == (2, 16, 16)
    pe = PromptEncoder(16)
    assert pe(torch.rand(2, 3, 2), torch.zeros(2, 3, dtype=torch.long)).shape == (2, 3, 16)


def test_mask_output_shape():
    m = build_model(get_config("smoke"))
    imgs, pts, labs = data()
    out = m(imgs, pts, labs)
    assert out.shape == (2, 4, 4)
    assert torch.isfinite(out).all()


def test_prompt_sensitivity():
    torch.manual_seed(0)
    m = build_model(get_config("smoke")).eval()
    imgs, pts, labs = data()
    with torch.no_grad():
        a = m(imgs, pts, labs)
        b = m(imgs, pts + 4.0, 1 - labs)
    assert not torch.allclose(a, b)


def test_image_sensitivity():
    torch.manual_seed(0)
    m = build_model(get_config("smoke")).eval()
    imgs, pts, labs = data()
    with torch.no_grad():
        a = m(imgs, pts, labs)
        b = m(imgs + 1.0, pts, labs)
    assert not torch.allclose(a, b)


def test_gradients_flow():
    m = build_model(get_config("smoke"))
    imgs, pts, labs = data()
    m(imgs, pts, labs).sum().backward()
    assert m.image_encoder.patch_embed.weight.grad is not None
    assert m.prompt_encoder.point_proj.weight.grad is not None
    assert m.mask_decoder.mask_query.grad is not None
