"""
Tests for LoRA implementation.
Run with: pytest test_lora.py -v
"""
import pytest
import torch
import torch.nn as nn


# ============================================================
# Test Fixtures
# ============================================================

class SimpleModel(nn.Module):
    """Simple transformer-like model for testing."""
    def __init__(self):
        super().__init__()
        self.attention = nn.ModuleDict({
            "q_proj": nn.Linear(256, 256),
            "k_proj": nn.Linear(256, 256),
            "v_proj": nn.Linear(256, 256),
            "o_proj": nn.Linear(256, 256),
        })
        self.ffn = nn.ModuleDict({
            "gate_proj": nn.Linear(256, 1024),
            "up_proj": nn.Linear(256, 1024),
            "down_proj": nn.Linear(1024, 256),
        })
    
    def forward(self, x):
        q = self.attention["q_proj"](x)
        k = self.attention["k_proj"](x)
        v = self.attention["v_proj"](x)
        attn = self.attention["o_proj"](q + k + v)
        gate = self.ffn["gate_proj"](x)
        up = self.ffn["up_proj"](x)
        ffn = self.ffn["down_proj"](torch.nn.functional.silu(gate) * up)
        return attn + ffn


class _TestModel(nn.Module):
    """Simple model with Linear submodules for testing."""
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(64, 128)
        self.linear2 = nn.Linear(128, 64)
    
    def forward(self, x):
        return self.linear2(torch.relu(self.linear1(x)))


@pytest.fixture
def simple_model():
    return SimpleModel()


@pytest.fixture
def _test_model():
    return _TestModel()


# ============================================================
# Tests
# ============================================================

from lora import (
    LoRAConfig,
    LoRALinear,
    LoRAModel,
    apply_lora,
    save_lora_weights,
    load_lora_weights,
    get_lora_config,
)


class TestLoRAConfig:
    def test_default_config(self):
        config = LoRAConfig()
        assert config.r == 8
        assert config.alpha == 16.0
        assert config.scaling == 2.0  # alpha/r
        assert "q_proj" in config.target_modules
    
    def test_custom_config(self):
        config = LoRAConfig(r=16, alpha=32, target_modules=["custom"])
        assert config.r == 16
        assert config.scaling == 2.0
        assert config.target_modules == ["custom"]
    
    def test_r_zero_scaling(self):
        config = LoRAConfig(r=0, alpha=8)
        assert config.scaling == 0.0


class TestLoRALinear:
    def test_lora_linear_creation(self):
        config = LoRAConfig(r=4, alpha=8)
        layer = LoRALinear(256, 512, config)
        
        assert layer.in_features == 256
        assert layer.out_features == 512
        assert layer.r == 4
        assert layer.scaling == 2.0
    
    def test_lora_linear_parameters(self):
        config = LoRAConfig(r=4, alpha=8)
        layer = LoRALinear(64, 128, config)
        
        # Base weight should be frozen
        assert not layer.weight.requires_grad
        
        # LoRA params should be trainable
        assert layer.lora_A.requires_grad
        assert layer.lora_B.requires_grad
        
        # Count params
        trainable = layer.get_trainable_params()
        expected = 4 * 64 + 128 * 4  # A: (r, in), B: (out, r)
        assert trainable == expected
    
    def test_lora_linear_forward(self):
        config = LoRAConfig(r=4, alpha=8, dropout=0.0)
        layer = LoRALinear(64, 128, config)
        
        x = torch.randn(2, 10, 64)
        out = layer(x)
        
        assert out.shape == (2, 10, 128)
    
    def test_lora_linear_r_zero(self):
        """Test LoRA with r=0 (no adaptation)."""
        config = LoRAConfig(r=0, alpha=8)
        layer = LoRALinear(64, 128, config)
        
        assert layer.lora_A is None
        assert layer.lora_B is None
        
        x = torch.randn(2, 10, 64)
        out = layer(x)
        assert out.shape == (2, 10, 128)
    
    def test_merge_unmerge(self):
        config = LoRAConfig(r=4, alpha=8)
        layer = LoRALinear(64, 128, config)
        
        x = torch.randn(2, 10, 64)
        
        # Before merge
        out_before = layer(x)
        
        # Merge
        layer.merge_weights()
        out_merged = layer(x)
        
        # Should be same (within numerical precision)
        assert torch.allclose(out_before, out_merged, atol=1e-5)
        
        # Unmerge
        layer.unmerge_weights()
        out_unmerged = layer(x)
        assert torch.allclose(out_before, out_unmerged, atol=1e-5)
    
    def test_lora_dropout(self):
        config = LoRAConfig(r=4, alpha=8, dropout=0.5)
        layer = LoRALinear(64, 128, config)
        
        # Check dropout layer exists and has correct rate
        assert isinstance(layer.lora_dropout, nn.Dropout)
        assert layer.lora_dropout.p == 0.5
        
        # Check training/eval mode switching
        layer.train()
        assert layer.lora_dropout.training
        
        layer.eval()
        assert not layer.lora_dropout.training
        
        # In eval mode, forward should be deterministic
        x = torch.randn(2, 10, 64)
        out3 = layer(x)
        out4 = layer(x)
        assert torch.allclose(out3, out4)


class TestLoRAModel:
    def test_lora_model_creation(self, simple_model):
        config = LoRAConfig(r=4, alpha=8)
        lora_model = LoRAModel(simple_model, config)
        
        assert isinstance(lora_model, nn.Module)
        assert lora_model.get_lora_params() > 0
    
    def test_lora_model_forward(self, simple_model):
        config = LoRAConfig(r=4, alpha=8)
        lora_model = LoRAModel(simple_model, config)
        
        x = torch.randn(2, 10, 256)
        out = lora_model(x)
        
        assert out.shape == (2, 10, 256)
    
    def test_trainable_params_count(self, simple_model):
        config = LoRAConfig(r=4, alpha=8)
        lora_model = LoRAModel(simple_model, config)
        
        total = sum(p.numel() for p in lora_model.parameters())
        trainable = lora_model.get_trainable_params()
        lora_params = lora_model.get_lora_params()
        
        # LoRA params should be a small fraction
        assert trainable == lora_params
        # For small test model, LoRA params can be >1% (base model is tiny)
        assert trainable < total * 0.05  # Less than 5%
    
    def test_bias_training_options(self, simple_model):
        # Test bias="all"
        config = LoRAConfig(r=4, alpha=8, bias="all")
        lora_model = LoRAModel(simple_model, config)
        
        # Check that some bias params are trainable
        bias_trainable = sum(1 for n, p in lora_model.named_parameters() 
                           if "bias" in n and p.requires_grad)
        assert bias_trainable > 0
    
    def test_merge_unmerge_model(self, simple_model):
        config = LoRAConfig(r=4, alpha=8)
        lora_model = LoRAModel(simple_model, config)
        
        x = torch.randn(2, 10, 256)
        out_before = lora_model(x)
        
        lora_model.merge_weights()
        out_merged = lora_model(x)
        assert torch.allclose(out_before, out_merged, atol=1e-5)
        
        lora_model.unmerge_weights()
        out_unmerged = lora_model(x)
        assert torch.allclose(out_before, out_unmerged, atol=1e-5)


class TestLoRAUtilities:
    def test_apply_lora(self, _test_model):
        lora_model = apply_lora(_test_model, r=4, alpha=8)
        
        assert isinstance(lora_model, LoRAModel)
        assert lora_model.get_lora_params() > 0
    
    def test_save_load_lora_weights(self):
        config = LoRAConfig(r=4, alpha=8)
        
        # Create first model with fixed seed
        torch.manual_seed(42)
        model1 = SimpleModel()
        lora_model1 = LoRAModel(model1, config)
        
        # Save
        save_lora_weights(lora_model1, "/tmp/test_lora.pt")
        
        # Create second model with same seed
        torch.manual_seed(42)
        model2 = SimpleModel()
        lora_model2 = LoRAModel(model2, config)
        load_lora_weights(lora_model2, "/tmp/test_lora.pt")
        
        # Compare outputs
        x = torch.randn(2, 10, 256)
        with torch.no_grad():
            out1 = lora_model1(x)
            out2 = lora_model2(x)
        assert torch.allclose(out1, out2)
    
    def test_get_lora_config_presets(self):
        llama_config = get_lora_config("llama", r=8, alpha=16)
        assert "q_proj" in llama_config.target_modules
        assert "gate_proj" in llama_config.target_modules
        
        mistral_config = get_lora_config("mistral", r=8, alpha=16)
        assert mistral_config.target_modules == llama_config.target_modules
        
        gpt2_config = get_lora_config("gpt2", r=8, alpha=16)
        assert "c_attn" in gpt2_config.target_modules
        
        bert_config = get_lora_config("bert", r=8, alpha=16)
        assert "query" in bert_config.target_modules


class TestIntegration:
    def test_training_step(self, _test_model):
        """Test that gradients flow through LoRA params."""
        lora_model = apply_lora(_test_model, r=4, alpha=8)
        
        x = torch.randn(2, 64)
        target = torch.randn(2, 64)
        
        optimizer = torch.optim.AdamW(lora_model.parameters(), lr=1e-3)
        optimizer.zero_grad()
        
        out = lora_model(x)
        loss = torch.nn.functional.mse_loss(out, target)
        loss.backward()
        optimizer.step()
        
        # Check LoRA params have gradients
        for name, param in lora_model.named_parameters():
            if "lora_" in name:
                assert param.grad is not None
                assert not torch.isnan(param.grad).any()
    
    def test_freeze_base_weights(self, _test_model):
        """Base weights should remain frozen during training."""
        lora_model = apply_lora(_test_model, r=4, alpha=8)
        
        x = torch.randn(2, 64)
        target = torch.randn(2, 64)
        
        optimizer = torch.optim.AdamW(lora_model.parameters(), lr=1e-3)
        optimizer.zero_grad()
        
        out = lora_model(x)
        loss = torch.nn.functional.mse_loss(out, target)
        loss.backward()
        optimizer.step()
        
        # Base weights should not have gradients (requires_grad=False)
        for name, param in lora_model.named_parameters():
            if "weight" in name and "lora_" not in name:
                assert not param.requires_grad, f"Base weight {name} should be frozen"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])