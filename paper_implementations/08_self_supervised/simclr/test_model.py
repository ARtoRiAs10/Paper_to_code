import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import nt_xent_loss, augment, SimCLR, build_model


def test_nt_xent_identical_pairs_low_loss():
    z = torch.randn(4, 16)
    loss = nt_xent_loss(z, z.clone(), temperature=0.1)
    assert loss.item() < 1.0  # matched pairs dominate similarity


def test_nt_xent_range_and_symmetry():
    z1 = torch.randn(4, 16); z2 = torch.randn(4, 16)
    l1 = nt_xent_loss(z1, z2)
    l2 = nt_xent_loss(z2, z1)
    assert torch.isfinite(l1) and l1.item() > 0
    assert abs(l1.item() - l2.item()) < 1e-5
    # random embeddings: loss near log(2B-1)
    assert abs(l1.item() - torch.log(torch.tensor(7.0)).item()) < 1.5


def test_encoder_and_projector_shapes():
    m = build_model(get_config("smoke"))
    x = torch.randn(4, 64)
    assert m.encode(x).shape == (4, 32)
    z = m.projector(m.encode(x))
    assert z.shape == (4, 16)


def test_augment_deterministic_with_generator():
    g1 = torch.Generator().manual_seed(0)
    g2 = torch.Generator().manual_seed(0)
    x = torch.randn(4, 64)
    assert torch.allclose(augment(x, generator=g1), augment(x, generator=g2))
    assert not torch.allclose(augment(x, generator=torch.Generator().manual_seed(1)), x)


def test_overfit_pair_loss_decreases():
    torch.manual_seed(0)
    cfg = get_config("smoke")
    m = build_model(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg.lr)
    x1 = torch.randn(4, 64); x2 = torch.randn(4, 64)
    losses = []
    for _ in range(60):
        opt.zero_grad()
        loss = m(x1, x2, temperature=cfg.temperature)
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.5


def test_gradients_flow():
    m = build_model(get_config("smoke"))
    loss = m(torch.randn(2, 64), torch.randn(2, 64))
    loss.backward()
    assert m.encoder.net[0].weight.grad is not None
    assert m.projector.net[0].weight.grad is not None
