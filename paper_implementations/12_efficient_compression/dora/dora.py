"""
DoRA: Weight-Decomposed Low-Rank Adaptation
Implementation based on: https://arxiv.org/abs/2402.09353

Key innovations:
- Decompose pre-trained weight into magnitude and direction:
    W = m * (V / ||V||_c)
  where m is a scalar magnitude vector, V is direction matrix
- Apply LoRA to the direction component only
- MLP: W' = m * (W_0 + BA) / ||W_0 + BA||_c
- Outperforms LoRA at same parameter count; more similar to full fine-tuning
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DoRAConfig:
    r: int = 8
    alpha: float = 16.0
    dropout: float = 0.0
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ])
    use_dora: bool = True
    @property
    def scaling(self):
        return self.alpha / self.r if self.r > 0 else 0.0


class DoRALinear(nn.Module):
    """
    DoRA Linear: weight-decomposed low-rank adaptation.

    Forward:
      W_combined = W_0 + scaling * B @ A    (direction update)
      W_norm = W_combined / ||W_combined||_col  (column-norm)
      W_eff = magnitude * W_norm
      y = x @ W_eff^T (+ bias)
    """

    def __init__(self, in_features, out_features, config: DoRAConfig, bias=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.config = config
        self.r = config.r
        self.scaling = config.scaling

        # Frozen base weight
        self.weight = nn.Parameter(torch.empty(out_features, in_features), requires_grad=False)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        if self.r > 0:
            self.lora_A = nn.Parameter(torch.empty(self.r, in_features))
            self.lora_B = nn.Parameter(torch.empty(out_features, self.r))
            self.lora_dropout = nn.Dropout(config.dropout)
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)
            self.lora_dropout = nn.Identity()

        # Magnitude vector: initialized from column norms of base weight
        self.magnitude = nn.Parameter(torch.empty(out_features, 1))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        if self.r > 0:
            nn.init.normal_(self.lora_A, mean=0.0, std=0.02)
            nn.init.zeros_(self.lora_B)
        # Column-wise norm as magnitude init
        with torch.no_grad():
            col_norm = torch.linalg.norm(self.weight, dim=1, keepdim=True)
            self.magnitude.data.copy_(col_norm)

    def get_effective_weight(self):
        """Combine base weight + LoRA delta, then apply magnitude decomposition."""
        if self.r > 0:
            lora_delta = (self.lora_B @ self.lora_A) * self.scaling
            W_combined = self.weight + lora_delta
        else:
            W_combined = self.weight

        if not self.config.use_dora or self.r == 0:
            return W_combined

        # Column-wise normalization then rescale by learned magnitude
        col_norm = torch.linalg.norm(W_combined, dim=1, keepdim=True).clamp(min=1e-8)
        W_direction = W_combined / col_norm
        return self.magnitude * W_direction

    def forward(self, x):
        W = self.get_effective_weight()
        return F.linear(x, W, self.bias)

    def get_trainable_params(self):
        if self.r > 0:
            return self.lora_A.numel() + self.lora_B.numel() + self.magnitude.numel()
        return self.magnitude.numel() if self.config.use_dora else 0


class DoRAModel(nn.Module):
    """Wrapper applying DoRA to target modules of a base model."""

    def __init__(self, base_model: nn.Module, config: DoRAConfig):
        super().__init__()
        self.base_model = base_model
        self.config = config
        self.target_modules = config.target_modules
        self._replace_modules()

    def _replace_modules(self):
        for name, module in self.base_model.named_modules():
            if self._is_target(name) and isinstance(module, nn.Linear):
                parent = self._get_parent(name)
                child = name.split(".")[-1]
                dora = DoRALinear(module.in_features, module.out_features,
                                  self.config, bias=module.bias is not None)
                dora.weight.data = module.weight.data.clone()
                if module.bias is not None:
                    dora.bias.data = module.bias.data.clone()
                with torch.no_grad():
                    dora.magnitude.data = torch.linalg.norm(dora.weight, dim=1, keepdim=True)
                setattr(parent, child, dora)

    def _is_target(self, name):
        return any(t in name for t in self.target_modules)

    def _get_parent(self, name):
        parts = name.split(".")
        parent = self.base_model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        return parent

    def forward(self, *args, **kwargs):
        return self.base_model(*args, **kwargs)

    def get_lora_params(self):
        return sum(m.get_trainable_params() for m in self.base_model.modules()
                   if isinstance(m, DoRALinear))

    def get_trainable_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def print_trainable_params(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = self.get_trainable_params()
        dora_params = self.get_lora_params()
        print(f"Total params: {total:,}")
        print(f"Trainable params: {trainable:,}")
        print(f"DoRA params: {dora_params:,}")
        print(f"Trainable %: {100 * trainable / total:.4f}%")


def apply_dora(model, r=8, alpha=16.0, target_modules=None, dropout=0.0, use_dora=True):
    if target_modules is None:
        target_modules = []
        for name, m in model.named_modules():
            if isinstance(m, nn.Linear):
                target_modules.append(name)
    config = DoRAConfig(r=r, alpha=alpha, target_modules=target_modules,
                        dropout=dropout, use_dora=use_dora)
    return DoRAModel(model, config)


if __name__ == "__main__":
    print("Testing DoRA implementation...")
    class TestModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear1 = nn.Linear(256, 512)
            self.linear2 = nn.Linear(512, 256)
        def forward(self, x):
            return self.linear2(F.relu(self.linear1(x)))

    torch.manual_seed(0)
    model = TestModel()
    dora = apply_dora(model, r=4, alpha=8, target_modules=["linear1", "linear2"])
    dora.print_trainable_params()
    x = torch.randn(2, 10, 256)
    out = dora(x)
    print(f"Output shape: {out.shape}")

    # Verify DoRA layer magnitude is learned separately
    layer = DoRALinear(64, 128, DoRAConfig(r=4, alpha=8))
    x = torch.randn(2, 10, 64)
    out = layer(x)
    print(f"DoRALinear output: {out.shape}")
    print(f"DoRALinear trainable: {layer.get_trainable_params()}")

    # Verify magnitude init = column norm of base weight
    expected_mag = torch.linalg.norm(layer.weight, dim=1, keepdim=True)
    assert torch.allclose(layer.magnitude, expected_mag, atol=1e-4)
    print("Magnitude initialization OK!")
    print("\nAll tests passed!")