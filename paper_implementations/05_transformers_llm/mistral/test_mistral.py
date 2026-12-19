"""
Tests for Mistral implementation.
Run with: pytest test_mistral.py -v
"""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mistral import (
    MistralConfig,
    Mistral,
    RMSNorm,
    SwiGLU,
    SlidingWindowAttention,
    TransformerBlock,
    precompute_freqs_cis,
    apply_rotary_emb,
    MISTRAL_CONFIGS,
)


class TestRMSNorm:
    def test_rmsnorm_shape(self):
        norm = RMSNorm(256)
        x = torch.randn(2, 10, 256)
        out = norm(x)
        assert out.shape == x.shape
    
    def test_rmsnorm_no_bias(self):
        norm = RMSNorm(256)
        params = list(norm.parameters())
        assert len(params) == 1
    
    def test_rmsnorm_normalization(self):
        norm = RMSNorm(256, eps=1e-5)
        x = torch.randn(100, 256) * 10
        out = norm(x)
        rms = torch.sqrt(out.pow(2).mean(-1))
        assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3)


class TestSwiGLU:
    def test_swiglu_shape(self):
        swiglu = SwiGLU(256, 512)
        x = torch.randn(2, 10, 256)
        out = swiglu(x)
        assert out.shape == (2, 10, 256)


class TestRoPE:
    def test_precompute_freqs_cis(self):
        freqs = precompute_freqs_cis(64, 128, 1000000.0)
        assert freqs.shape == (128, 32)
        assert freqs.dtype == torch.complex64
    
    def test_apply_rotary_emb(self):
        bsz, seqlen, n_heads, head_dim = 2, 10, 8, 64
        xq = torch.randn(bsz, seqlen, n_heads, head_dim)
        xk = torch.randn(bsz, seqlen, n_heads, head_dim)
        freqs_cis = precompute_freqs_cis(head_dim, seqlen)
        
        xq_out, xk_out = apply_rotary_emb(xq, xk, freqs_cis)
        
        assert xq_out.shape == xq.shape
        assert xk_out.shape == xk.shape
        assert torch.allclose(xq_out.pow(2).sum(-1), xq.pow(2).sum(-1), atol=1e-4)


class TestSlidingWindowAttention:
    def test_attention_shape(self):
        config = MistralConfig(dim=256, n_heads=8, n_kv_heads=2, n_layers=1)
        attn = SlidingWindowAttention(config)
        x = torch.randn(2, 16, 256)
        out = attn(x)
        assert out.shape == (2, 16, 256)
    
    def test_sliding_window_mask(self):
        config = MistralConfig(dim=256, n_heads=8, n_kv_heads=2, n_layers=1, sliding_window=8)
        attn = SlidingWindowAttention(config)
        x = torch.randn(1, 16, 256)
        out = attn(x)
        assert out.shape == (1, 16, 256)
    
    def test_grouped_query_attention(self):
        config = MistralConfig(dim=256, n_heads=8, n_kv_heads=2, n_layers=1)
        attn = SlidingWindowAttention(config)
        assert config.actual_n_kv_heads == 2
        assert config.n_heads // config.actual_n_kv_heads == 4


class TestTransformerBlock:
    def test_block_shape(self):
        config = MistralConfig(dim=256, n_heads=8, n_kv_heads=2, n_layers=1)
        block = TransformerBlock(config)
        x = torch.randn(2, 16, 256)
        out = block(x)
        assert out.shape == (2, 16, 256)
    
    def test_residual_connection(self):
        config = MistralConfig(dim=128, n_heads=4, n_kv_heads=2, n_layers=1)
        block = TransformerBlock(config)
        x = torch.randn(1, 8, 128)
        out = block(x)
        assert not torch.allclose(out, x)


class TestMistralConfig:
    def test_preset_config(self):
        config = MISTRAL_CONFIGS["7B"]
        assert config.dim == 4096
        assert config.n_layers == 32
        assert config.n_heads == 32
        assert config.n_kv_heads == 8
        assert config.sliding_window == 4096
        assert config.rope_theta == 1000000.0
    
    def test_head_dim(self):
        config = MistralConfig(dim=512, n_heads=8)
        assert config.head_dim == 64


@pytest.fixture
def small_model():
    config = MistralConfig(
        dim=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        vocab_size=1000,
        hidden_dim=512,
        max_seq_len=64,
        sliding_window=32
    )
    return Mistral(config)


class TestMistralModel:
    
    def test_model_creation(self, small_model):
        assert isinstance(small_model, nn.Module)
        assert small_model.get_num_params() > 0
    
    def test_forward_shape(self, small_model):
        x = torch.randint(0, 1000, (2, 32))
        logits, loss = small_model(x, targets=x)
        assert logits.shape == (2, 32, 1000)
        assert loss is not None
        assert loss.ndim == 0
    
    def test_forward_without_targets(self, small_model):
        x = torch.randint(0, 1000, (2, 32))
        logits, loss = small_model(x)
        assert logits.shape == (2, 32, 1000)
        assert loss is None
    
    def test_generation(self, small_model):
        prompt = torch.randint(0, 1000, (1, 10))
        generated = small_model.generate(prompt, max_new_tokens=5, temperature=0.5)
        assert generated.shape == (1, 15)
    
    def test_weight_tying(self):
        config = MistralConfig(dim=128, n_layers=1, n_heads=4, n_kv_heads=2, vocab_size=1000, tie_weights=True)
        model = Mistral(config)
        assert model.output.weight is model.tok_embeddings.weight
    
    def test_from_preset(self):
        cfg = MISTRAL_CONFIGS["7B"]
        assert cfg.dim == 4096
        assert cfg.n_layers == 32
        assert cfg.n_kv_heads == 8

class TestIntegration:
    def test_train_step(self):
        """Full training step works."""
        config = MistralConfig(dim=256, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=1000, hidden_dim=512)
        model = Mistral(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        
        x = torch.randint(0, 1000, (2, 32))
        targets = x.clone()
        
        model.train()
        optimizer.zero_grad()
        logits, loss = model(x, targets=targets)
        loss.backward()
        optimizer.step()
        
        assert loss.item() > 0
    
    def test_eval_mode(self, small_model):
        small_model.eval()
        x = torch.randint(0, 1000, (1, 16))
        with torch.no_grad():
            logits, loss = small_model(x)
        assert logits.shape == (1, 16, 1000)
        assert loss is None
    
    def test_gradient_flow(self, small_model):
        x = torch.randint(0, 1000, (2, 16))
        targets = x.clone()
        logits, loss = small_model(x, targets=targets)
        loss.backward()
        
        for name, param in small_model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
            assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])