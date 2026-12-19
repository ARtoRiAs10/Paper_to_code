"""Magnitude pruning / lottery-ticket primitives (Frankle & Carbin 2019)."""
from __future__ import annotations
import torch
import torch.nn as nn

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


def compute_magnitude_mask(weight: torch.Tensor, sparsity: float) -> torch.Tensor:
    """Boolean mask keeping the largest (1 - sparsity) fraction of |weight|."""
    if not 0.0 <= sparsity < 1.0:
        raise ValueError("sparsity must be in [0, 1)")
    flat = weight.detach().abs().flatten()
    n_keep = int(round(flat.numel() * (1.0 - sparsity)))
    n_keep = max(n_keep, 1)
    if n_keep >= flat.numel():
        return torch.ones_like(weight, dtype=torch.bool)
    threshold = flat.kthvalue(flat.numel() - n_keep + 1).values
    return weight.detach().abs() >= threshold


def prune_linear_(linear: nn.Linear, sparsity: float) -> torch.Tensor:
    """Zero smallest-magnitude weights in place and register a mask buffer."""
    mask = compute_magnitude_mask(linear.weight, sparsity)
    with torch.no_grad():
        linear.weight.mul_(mask.to(linear.weight.dtype))
    linear.register_buffer("weight_mask", mask)
    return mask


def global_magnitude_prune_(model: nn.Module, sparsity: float) -> None:
    """Prune the smallest |w| globally across all Linear weights."""
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    if not linears:
        return
    all_w = torch.cat([m.weight.detach().abs().flatten() for m in linears])
    n_keep = max(int(round(all_w.numel() * (1.0 - sparsity))), 1)
    threshold = all_w.kthvalue(all_w.numel() - n_keep + 1).values
    for m in linears:
        mask = m.weight.detach().abs() >= threshold
        with torch.no_grad():
            m.weight.mul_(mask.to(m.weight.dtype))
        m.register_buffer("weight_mask", mask)


def iterative_prune_(model: nn.Module, target_sparsity: float, steps: int = 5) -> list:
    sparsities = []
    for i in range(1, steps + 1):
        s = target_sparsity * i / steps
        global_magnitude_prune_(model, s)
        sparsities.append(s)
    return sparsities


def masked_forward_fix_(model: nn.Module) -> None:
    """Re-apply registered masks (call after optimizer steps to keep zeros)."""
    for m in model.modules():
        if isinstance(m, nn.Linear) and hasattr(m, "weight_mask"):
            with torch.no_grad():
                m.weight.mul_(m.weight_mask.to(m.weight.dtype))


def build_model(config: Config = None) -> nn.Sequential:
    if config is None:
        config = get_config("smoke")
    in_dim = config.model_kwargs.get("input_dim", 8)
    return nn.Sequential(nn.Linear(in_dim, 32), nn.ReLU(),
                         nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 4))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    global_magnitude_prune_(m, 0.5)
    print("pruned zero frac:", float((m[0].weight == 0).float().mean()))
