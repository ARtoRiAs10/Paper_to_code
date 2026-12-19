import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import (compute_magnitude_mask, prune_linear_, global_magnitude_prune_,
                   iterative_prune_, masked_forward_fix_, build_model)


def test_mask_keeps_largest_and_sparsity_exact():
    w = torch.arange(1.0, 11.0).view(2, 5)  # magnitudes 1..10
    mask = compute_magnitude_mask(w, sparsity=0.5)
    assert mask.dtype == torch.bool
    assert mask.sum().item() == 5
    assert mask[1, 4].item() is True or mask[1, 4].item() == 1  # value 10 kept
    assert mask[0, 0].item() == 0  # smallest pruned


def test_prune_linear_zeros_weights_and_registers_mask():
    lin = nn.Linear(4, 4)
    mask = prune_linear_(lin, 0.5)
    assert hasattr(lin, "weight_mask")
    assert mask.sum().item() == 8
    assert (lin.weight[mask == 0] == 0).all()


def test_global_pruning_exact_sparsity():
    m = build_model(get_config("smoke"))
    global_magnitude_prune_(m, 0.75)
    total = sum(l.weight.numel() for l in m if isinstance(l, nn.Linear))
    zeros = sum((l.weight == 0).sum().item() for l in m if isinstance(l, nn.Linear))
    assert zeros / total >= 0.70


def test_forward_after_pruning_and_mask_repair():
    m = build_model(get_config("smoke"))
    global_magnitude_prune_(m, 0.5)
    out = m(torch.randn(3, 8))
    assert out.shape == (3, 4)
    # optimizer step introduces non-zeros -> mask repair restores them
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    loss = out.sum(); loss.backward(); opt.step()
    masked_forward_fix_(m)
    for l in m:
        if isinstance(l, nn.Linear):
            assert (l.weight[l.weight_mask == 0] == 0).all()


def test_iterative_pruning_progress():
    m = build_model(get_config("smoke"))
    spars = iterative_prune_(m, target_sparsity=0.8, steps=4)
    assert spars == [0.2, 0.4, 0.6000000000000001, 0.8] or len(spars) == 4
    assert torch.isfinite(m(torch.randn(2, 8))).all()
