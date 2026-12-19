"""
Tests for DoRA implementation.
"""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from dora import DoRAConfig, DoRALinear, DoRAModel, apply_dora


class TestDoRALinear:
    def test_creation_and_shapes(self):
        layer = DoRALinear(64, 128, DoRAConfig(r=4, alpha=8))
        assert layer.magnitude.shape == (128, 1)
        assert layer.lora_A.shape == (4, 64)
        assert layer.lora_B.shape == (128, 4)
        x = torch.randn(2, 10, 64)
        assert layer(x).shape == (2, 10, 128)

    def test_magnitude_init_column_norm(self):
        layer = DoRALinear(64, 128, DoRAConfig(r=4, alpha=8))
        expected = torch.linalg.norm(layer.weight, dim=1, keepdim=True)
        assert torch.allclose(layer.magnitude.data, expected, atol=1e-4)

    def test_effective_weight_direction_norm(self):
        """With DoRA, effective weight columns should have norm == magnitude."""
        layer = DoRALinear(64, 128, DoRAConfig(r=4, alpha=8))
        W = layer.get_effective_weight()
        norms = torch.linalg.norm(W, dim=1, keepdim=True)
        assert torch.allclose(norms, layer.magnitude, atol=1e-4)

    def test_trainable_params(self):
        layer = DoRALinear(64, 128, DoRAConfig(r=4, alpha=8))
        # A + B + magnitude
        expected = 4 * 64 + 128 * 4 + 128
        assert layer.get_trainable_params() == expected

    def test_dora_disabled_uses_lora_only(self):
        layer = DoRALinear(64, 128, DoRAConfig(r=4, alpha=8, use_dora=False))
        x = torch.randn(2, 10, 64)
        assert layer(x).shape == (2, 10, 128)


class TestDoRAModel:
    def test_apply_and_forward(self):
        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = nn.Linear(64, 128)
                self.linear2 = nn.Linear(128, 64)
            def forward(self, x):
                return self.linear2(F.relu(self.linear1(x)))

        model = M()
        dora = apply_dora(model, r=4, alpha=8, target_modules=["linear1", "linear2"])
        x = torch.randn(2, 10, 64)
        assert dora(x).shape == (2, 10, 64)
        assert dora.get_lora_params() > 0

    def test_training_step(self):
        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(64, 64)
            def forward(self, x):
                return self.linear(x)

        model = M()
        dora = apply_dora(model, r=4, alpha=8, target_modules=["linear"])
        opt = torch.optim.AdamW([p for p in dora.parameters() if p.requires_grad], lr=1e-3)
        x = torch.randn(2, 64)
        target = torch.randn(2, 64)
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(dora(x), target)
        loss.backward()
        opt.step()
        assert loss.item() > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])