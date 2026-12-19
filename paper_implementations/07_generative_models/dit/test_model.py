import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import DiT, DiTBlock, sinusoidal_embedding, build_model


def test_forward_shape():
    m = build_model(get_config("smoke"))
    x = torch.randn(4, 1, 8, 8)
    t = torch.tensor([0, 1, 2, 3])
    assert m(x, t).shape == x.shape


def test_timestep_embedding_and_conditioning():
    emb = sinusoidal_embedding(torch.tensor([0, 5]), 16)
    assert emb.shape == (2, 16)
    torch.manual_seed(0)
    m = build_model(get_config("smoke")).eval()
    with torch.no_grad():
        # zero-init gates/outputs mean untrained DiT predicts 0 -> randomise to test conditioning
        m.final_linear.weight.normal_(0, 0.1)
        for blk in m.blocks:
            blk.adaLN[-1].weight.normal_(0, 0.1)
    x = torch.randn(1, 1, 8, 8)
    with torch.no_grad():
        a = m(x, torch.tensor([0]))
        b = m(x, torch.tensor([10]))
    assert not torch.allclose(a, b)


def test_adaln_zero_blocks_start_as_identity():
    torch.manual_seed(0)
    blk = DiTBlock(16, 2).eval()
    x = torch.randn(2, 4, 16)
    c = torch.randn(2, 16)
    with torch.no_grad():
        out = blk(x, c)
    # zero-initialised gates -> block starts as identity
    assert torch.allclose(out, x, atol=1e-5)


def test_training_loss_decreases():
    torch.manual_seed(0)
    cfg = get_config("smoke")
    m = build_model(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg.lr)
    x0 = torch.randn(4, 1, 8, 8)
    noise = torch.randn_like(x0)
    t = torch.randint(0, 20, (4,))
    target = noise
    x_t = x0 + noise * 0.1
    losses = []
    for _ in range(50):
        opt.zero_grad()
        loss = nn.functional.mse_loss(m(x_t, t), target)
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.5


def test_gradients_flow():
    m = build_model(get_config("smoke"))
    loss = m(torch.randn(2, 1, 8, 8), torch.tensor([1, 2])).pow(2).mean()
    loss.backward()
    assert m.patchify.weight.grad is not None
    assert m.blocks[0].adaLN[-1].weight.grad is not None
