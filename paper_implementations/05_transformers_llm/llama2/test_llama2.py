"""
Tests for LLaMA 2 implementation.
Run with: pytest test_llama2.py -v
"""
import pytest
import torch

from llama2 import (
    LLaMA2Config,
    LLaMA2,
    GroupedQueryAttention,
    RMSNorm,
    SwiGLU,
    LLAMA2_CONFIGS,
    format_llama2_chat,
)


class TestLLaMA2Config:
    def test_preset_configs(self):
        for name in ["7B", "13B", "70B"]:
            config = LLAMA2_CONFIGS[name]
            assert config.dim > 0
            assert config.n_layers > 0
            assert config.n_heads > 0
            assert config.n_kv_heads > 0
            assert config.max_seq_len == 4096
    
    def test_gqa_configs(self):
        # 7B: 32 heads, 4 KV heads -> 8x repetition
        assert LLAMA2_CONFIGS["7B"].n_kv_heads == 4
        assert LLAMA2_CONFIGS["7B"].n_heads == 32
        assert LLAMA2_CONFIGS["7B"].n_heads // LLAMA2_CONFIGS["7B"].n_kv_heads == 8
        
        # 13B: 40 heads, 8 KV heads -> 5x repetition
        assert LLAMA2_CONFIGS["13B"].n_kv_heads == 8
        assert LLAMA2_CONFIGS["13B"].n_heads == 40
        assert LLAMA2_CONFIGS["13B"].n_heads // LLAMA2_CONFIGS["13B"].n_kv_heads == 5
        
        # 70B: 64 heads, 8 KV heads -> 8x repetition
        assert LLAMA2_CONFIGS["70B"].n_kv_heads == 8
        assert LLAMA2_CONFIGS["70B"].n_heads == 64
        assert LLAMA2_CONFIGS["70B"].n_heads // LLAMA2_CONFIGS["70B"].n_kv_heads == 8
    
    def test_max_seq_len(self):
        for config in LLAMA2_CONFIGS.values():
            assert config.max_seq_len == 4096


class TestGroupedQueryAttention:
    def test_gqa_shape(self):
        config = LLaMA2Config(dim=256, n_heads=8, n_kv_heads=2, n_layers=1)
        attn = GroupedQueryAttention(config)
        x = torch.randn(2, 16, 256)
        out = attn(x)
        assert out.shape == (2, 16, 256)
    
    def test_gqa_repetition(self):
        config = LLaMA2Config(dim=256, n_heads=8, n_kv_heads=2, n_layers=1)
        assert config.n_heads // config.n_kv_heads == 4
    
    def test_gqa_no_repetition(self):
        # Standard MHA when n_kv_heads == n_heads
        config = LLaMA2Config(dim=256, n_heads=8, n_kv_heads=8, n_layers=1)
        attn = GroupedQueryAttention(config)
        assert config.n_heads == config.n_kv_heads
        assert config.n_heads // config.n_kv_heads == 1


@pytest.fixture
def small_model():
    config = LLaMA2Config(
        dim=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        vocab_size=1000,
        max_seq_len=256
    )
    return LLaMA2(config)


class TestLLaMA2Model:
    
    def test_model_creation(self, small_model):
        assert small_model.get_num_params() > 0
    
    def test_forward_shape(self, small_model):
        x = torch.randint(0, 1000, (2, 32))
        logits, loss = small_model(x, targets=x)
        assert logits.shape == (2, 32, 1000)
        assert loss is not None
    
    def test_gqa_forward(self, small_model):
        """Test GQA works correctly in forward pass."""
        x = torch.randint(0, 1000, (2, 16))
        logits, _ = small_model(x)
        assert logits.shape == (2, 16, 1000)
    
    def test_generation(self, small_model):
        prompt = torch.randint(0, 1000, (1, 10))
        generated = small_model.generate(prompt, max_new_tokens=5, temperature=0.5)
        assert generated.shape == (1, 15)
    
    def test_presets(self):
        from llama2 import LLAMA2_CONFIGS
        for name in ["7B", "13B", "70B"]:
            cfg = LLAMA2_CONFIGS[name]
            assert cfg.max_seq_len == 4096
            assert cfg.n_kv_heads > 0
            assert cfg.n_kv_heads <= cfg.n_heads


class TestChatTemplate:
    def test_format_chat(self):
        system = "You are a helpful assistant."
        user = "Hello!"
        formatted = format_llama2_chat(system, user)
        assert "<<" in formatted
        assert ">>" in formatted
        assert system in formatted
        assert user in formatted


class TestIntegration:
    def test_train_step(self):
        config = LLaMA2Config(dim=256, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=1000)
        model = LLaMA2(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        
        x = torch.randint(0, 1000, (2, 32))
        targets = x.clone()
        
        model.train()
        optimizer.zero_grad()
        logits, loss = model(x, targets=targets)
        loss.backward()
        optimizer.step()
        
        assert loss.item() > 0
    
    def test_gradient_flow(self, small_model):
        x = torch.randint(0, 1000, (2, 16))
        targets = x.clone()
        logits, loss = small_model(x, targets=targets)
        loss.backward()
        
        for name, param in small_model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])