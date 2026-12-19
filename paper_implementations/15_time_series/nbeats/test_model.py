import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import trend_basis, NBeatsBlock, NBeats, build_model


def test_trend_basis_shape_and_values():
    B = trend_basis(5, 3)
    assert B.shape == (5, 3)
    assert torch.allclose(B[:, 0], torch.ones(5))
    assert torch.allclose(B[0, 0], B[-1, 0])


def test_block_backcast_forecast_shapes():
    blk = NBeatsBlock(input_len=24, output_len=12)
    x = torch.randn(4, 24)
    backcast, forecast = blk(x)
    assert backcast.shape == (4, 24)
    assert forecast.shape == (4, 12)


def test_model_forward_and_residual_stacking():
    blk = NBeatsBlock(24, 12)
    x = torch.randn(3, 24)
    b, f = blk(x)
    single = NBeats(24, 12, num_blocks=1)
    single.blocks[0].load_state_dict(blk.state_dict())
    assert torch.allclose(single(x), f, atol=1e-6)


def test_overfit_tiny_series():
    torch.manual_seed(0)
    # trend basis can represent a linear trend exactly
    m = NBeats(input_len=24, output_len=12, hidden=32, num_blocks=2,
               basis_dim=4, basis="trend")
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    x = torch.randn(4, 24)
    y = torch.linspace(-1.0, 1.0, 12).unsqueeze(0).expand(4, -1)
    losses = []
    for _ in range(120):
        opt.zero_grad()
        loss = nn.functional.mse_loss(m(x), y)
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.2


def test_trend_variant_and_gradients():
    m = NBeats(24, 12, num_blocks=2, basis="trend")
    out = m(torch.randn(2, 24))
    assert out.shape == (2, 12)
    out.sum().backward()
    assert m.blocks[0].theta_b.weight.grad is not None
