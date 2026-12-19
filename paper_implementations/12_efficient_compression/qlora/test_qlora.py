"""
Tests for QLoRA implementation.
Run with: pytest test_qlora.py -v
"""
import pytest
import torch
import torch.nn as nn

from qlora import (
    QLoRAConfig,
    QLoRALinear,
    QLoRAModel,
    PagedAdamW,
    apply_qlora,
    save_qlora_weights,
    load_qlora_weights,
    quantize_nf4,
    dequantize_nf4,
    double_quantize,
    double_dequantize,
    NF4_VALUES,
)


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(256, 512)
        self.linear2 = nn.Linear(512, 256)
    
    def forward(self, x):
        return self.linear2(torch.relu(self.linear1(x)))


@pytest.fixture
def simple_model():
    return SimpleModel()


class TestNF4Quantization:
    def test_nf4_values(self):
        assert NF4_VALUES.shape == (16,)
        assert NF4_VALUES[0] == -1.0
        assert NF4_VALUES[-1] == 1.0
        assert NF4_VALUES[7] == 0.0
    
    def test_quantize_dequantize(self):
        weight = torch.randn(256, 512)
        quantized, absmax = quantize_nf4(weight, block_size=64)
        
        assert quantized.dtype == torch.uint8
        assert quantized.shape[1] == 32
        assert absmax.shape[0] == quantized.shape[0]
        
        dequantized = dequantize_nf4(quantized, absmax, block_size=64, output_shape=(256, 512))
        assert dequantized.shape == (256, 512)
        
        error = (weight - dequantized).abs().mean()
        assert error < 0.1, f"Quantization error too high: {error}"
    
    def test_double_quantization(self):
        absmax = torch.rand(1000)
        dq_quantized, dq_absmax = double_quantize(absmax, block_size=256)
        
        assert dq_quantized.dtype == torch.uint8
        dq_dequantized = double_dequantize(dq_quantized, dq_absmax, block_size=256, original_size=absmax.shape[0])
        
        error = (absmax - dq_dequantized).abs().mean()
        assert error < 0.01, f"Double quantization error too high: {error}"


class TestQLoRALinear:
    def test_qlora_linear_creation(self):
        config = QLoRAConfig(r=4, alpha=8)
        layer = QLoRALinear(256, 512, config)
        
        assert layer.in_features == 256
        assert layer.out_features == 512
        assert layer.config.r == 4
        assert layer.config.scaling == 2.0
    
    def test_qlora_linear_parameters(self):
        config = QLoRAConfig(r=4, alpha=8)
        layer = QLoRALinear(64, 128, config)
        
        assert hasattr(layer, 'weight_quantized')
        assert hasattr(layer, 'weight_absmax')
        assert layer.weight_quantized.dtype == torch.uint8
        
        assert layer.lora_A.requires_grad
        assert layer.lora_B.requires_grad
        
        trainable = layer.get_trainable_params()
        expected = 4 * 64 + 128 * 4
        assert trainable == expected
    
    def test_quantize_weight(self):
        config = QLoRAConfig(r=4, alpha=8, block_size=64)
        layer = QLoRALinear(256, 512, config)
        
        weight = torch.randn(512, 256)
        layer.quantize_weight(weight)
        
        assert layer.weight_quantized.abs().sum() > 0
        assert layer.weight_absmax.abs().sum() > 0
    
    def test_forward(self):
        config = QLoRAConfig(r=4, alpha=8, block_size=64)
        layer = QLoRALinear(256, 512, config)
        
        weight = torch.randn(512, 256)
        layer.quantize_weight(weight)
        
        x = torch.randn(2, 10, 256)
        out = layer(x)
        
        assert out.shape == (2, 10, 512)
    
    def test_r_zero(self):
        config = QLoRAConfig(r=0, alpha=8)
        layer = QLoRALinear(64, 128, config)
        
        weight = torch.randn(128, 64)
        layer.quantize_weight(weight)
        
        x = torch.randn(2, 10, 64)
        out = layer(x)
        assert out.shape == (2, 10, 128)


class TestQLoRAModel:
    def test_qlora_model_creation(self, simple_model):
        config = QLoRAConfig(r=4, alpha=8, target_modules=["linear1", "linear2"])
        qlora_model = QLoRAModel(simple_model, config)
        
        assert isinstance(qlora_model, nn.Module)
        assert qlora_model.get_lora_params() > 0
    
    def test_qlora_model_forward(self, simple_model):
        config = QLoRAConfig(r=4, alpha=8, target_modules=["linear1", "linear2"])
        qlora_model = QLoRAModel(simple_model, config)
        
        x = torch.randn(2, 10, 256)
        out = qlora_model(x)
        
        assert out.shape == (2, 10, 256)
    
    def test_trainable_params(self, simple_model):
        config = QLoRAConfig(r=4, alpha=8, target_modules=["linear1", "linear2"])
        qlora_model = QLoRAModel(simple_model, config)
        
        trainable = qlora_model.get_trainable_params()
        lora_params = qlora_model.get_lora_params()
        
        assert trainable == lora_params
        assert trainable > 0


class TestQLoRAUtilities:
    def test_apply_qlora(self):
        model = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
        )
        
        qlora_model = apply_qlora(model, r=4, alpha=8, target_modules=["0", "2"])
        
        assert isinstance(qlora_model, QLoRAModel)
        assert qlora_model.get_lora_params() > 0
    
    def test_save_load_qlora_weights(self):
        config = QLoRAConfig(r=4, alpha=8, target_modules=["linear1", "linear2"])
        
        torch.manual_seed(42)
        qlora_model = QLoRAModel(SimpleModel(), config)
        save_qlora_weights(qlora_model, "/tmp/test_qlora.pt")
        
        torch.manual_seed(42)
        new_model = QLoRAModel(SimpleModel(), config)
        load_qlora_weights(new_model, "/tmp/test_qlora.pt")
        
        x = torch.randn(2, 10, 256)
        with torch.no_grad():
            out1 = qlora_model(x)
            out2 = new_model(x)
        assert torch.allclose(out1, out2)


class TestIntegration:
    def test_training_step(self, simple_model):
        """Test that gradients flow through QLoRA params."""
        config = QLoRAConfig(r=4, alpha=8, target_modules=["linear1", "linear2"])
        qlora_model = QLoRAModel(simple_model, config)
        
        x = torch.randn(2, 256)
        target = torch.randn(2, 256)
        
        optimizer = torch.optim.AdamW(qlora_model.parameters(), lr=1e-3)
        optimizer.zero_grad()
        
        out = qlora_model(x)
        loss = torch.nn.functional.mse_loss(out, target)
        loss.backward()
        optimizer.step()
        
        for name, param in qlora_model.named_parameters():
            if "lora_" in name:
                assert param.grad is not None
                assert not torch.isnan(param.grad).any()
    
    def test_paged_optimizer(self, simple_model):
        """Test PagedAdamW optimizer."""
        config = QLoRAConfig(r=4, alpha=8, target_modules=["linear1", "linear2"])
        qlora_model = QLoRAModel(simple_model, config)
        
        optimizer = PagedAdamW(qlora_model.parameters(), lr=1e-3)
        
        x = torch.randn(2, 256)
        target = torch.randn(2, 256)
        
        optimizer.zero_grad()
        out = qlora_model(x)
        loss = torch.nn.functional.mse_loss(out, target)
        loss.backward()
        optimizer.step()
        
        assert loss.item() > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])