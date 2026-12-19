"""
Tests for LLaMA implementation.
Run with: pytest test_llama.py -v
"""
import pytest
import torch
import torch.nn as nn

from llama import (
    LLaMAConfig,
    LLaMA,
    RMSNorm,
    SwiGLU,
    Attention,
    TransformerBlock,
    precompute_freqs_cis,
    apply_rotary_emb,
    LLAMA_CONFIGS,
    llama_loss,
)


class TestRMSNorm:
    def test_rmsnorm_shape(self):
        norm = RMSNorm(256)
        x = torch.randn(2, 10, 256)
        out = norm(x)
        assert out.shape == x.shape
    
    def test_rmsnorm_no_bias(self):
        """RMSNorm should not have bias parameter."""
        norm = RMSNorm(256)
        params = list(norm.parameters())
        assert len(params) == 1  # Only weight
    
    def test_rmsnorm_normalization(self):
        """Output should have unit RMS."""
        norm = RMSNorm(256, eps=1e-5)
        x = torch.randn(100, 256) * 10  # Large variance
        out = norm(x)
        rms = torch.sqrt(out.pow(2).mean(-1))
        assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3)


class TestSwiGLU:
    def test_swiglu_shape(self):
        swiglu = SwiGLU(256, 512)
        x = torch.randn(2, 10, 256)
        out = swiglu(x)
        assert out.shape == (2, 10, 256)
    
    def test_swiglu_activation(self):
        """SwiGLU should be non-linear and use SiLU."""
        swiglu = SwiGLU(64, 128)
        x = torch.randn(1, 1, 64)
        out = swiglu(x)
        # Should not be identity
        assert not torch.allclose(out, x)


class TestRoPE:
    def test_precompute_freqs_cis(self):
        freqs = precompute_freqs_cis(64, 128, 10000.0)
        assert freqs.shape == (128, 32)  # (seq_len, head_dim/2)
        assert freqs.dtype == torch.complex64
    
    def test_apply_rotary_emb(self):
        bsz, seqlen, n_heads, head_dim = 2, 10, 8, 64
        xq = torch.randn(bsz, seqlen, n_heads, head_dim)
        xk = torch.randn(bsz, seqlen, n_heads, head_dim)
        freqs_cis = precompute_freqs_cis(head_dim, seqlen)
        
        xq_out, xk_out = apply_rotary_emb(xq, xk, freqs_cis)
        
        assert xq_out.shape == xq.shape
        assert xk_out.shape == xk.shape
        # Rotary should preserve norm
        assert torch.allclose(xq_out.pow(2).sum(-1), xq.pow(2).sum(-1), atol=1e-4)


class TestAttention:
    def test_attention_shape(self):
        config = LLaMAConfig(dim=256, n_heads=8, n_layers=1)
        attn = Attention(config)
        x = torch.randn(2, 16, 256)
        out = attn(x)
        assert out.shape == (2, 16, 256)
    
    def test_attention_with_mask(self):
        config = LLaMAConfig(dim=256, n_heads=8, n_layers=1)
        attn = Attention(config)
        x = torch.randn(2, 16, 256)
        mask = torch.full((16, 16), float("-inf")).triu(1)
        out = attn(x, mask=mask)
        assert out.shape == (2, 16, 256)
    
    def test_grouped_query_attention(self):
        config = LLaMAConfig(dim=256, n_heads=8, n_kv_heads=2, n_layers=1)
        attn = Attention(config)
        assert config.actual_n_kv_heads == 2
        assert config.n_heads // config.actual_n_kv_heads == 4  # 4x repetition


class TestTransformerBlock:
    def test_block_shape(self):
        config = LLaMAConfig(dim=256, n_heads=8, n_layers=1)
        block = TransformerBlock(config)
        x = torch.randn(2, 16, 256)
        out = block(x)
        assert out.shape == (2, 16, 256)
    
    def test_residual_connection(self):
        """Output should be different from input (residual)."""
        config = LLaMAConfig(dim=128, n_heads=4, n_layers=1)
        block = TransformerBlock(config)
        x = torch.randn(1, 8, 128)
        out = block(x)
        assert not torch.allclose(out, x)


class TestLLaMAConfig:
    def test_preset_configs(self):
        for name in ["7B", "13B", "33B", "65B"]:
            config = LLAMA_CONFIGS[name]
            assert config.dim > 0
            assert config.n_layers > 0
            assert config.n_heads > 0
            assert config.vocab_size == 32000
    
    def test_ffn_hidden_dim_calculation(self):
        config = LLaMAConfig(dim=4096)
        # Should be multiple of 256
        assert config.ffn_hidden_dim % 256 == 0
        # Approximate: 4 * 4096 * 2/3 = ~10922 -> rounded to 11008
        assert abs(config.ffn_hidden_dim - 11008) <= 256
    
    def test_head_dim(self):
        config = LLaMAConfig(dim=512, n_heads=8)
        assert config.head_dim == 64


@pytest.fixture
def small_model():
    config = LLaMAConfig(
        dim=128,
        n_layers=2,
        n_heads=4,
        vocab_size=1000,
        max_seq_len=64
    )
    return LLaMA(config)


class TestLLaMAModel:
    
    def test_model_creation(self, small_model):
        assert isinstance(small_model, nn.Module)
        assert small_model.get_num_params() > 0
    
    def test_forward_shape(self, small_model):
        x = torch.randint(0, 1000, (2, 32))
        logits, loss = small_model(x, targets=x)
        assert logits.shape == (2, 32, 1000)
        assert loss is not None
        assert loss.ndim == 0  # Scalar loss
    
    def test_forward_without_targets(self, small_model):
        x = torch.randint(0, 1000, (2, 32))
        logits, loss = small_model(x)
        assert logits.shape == (2, 32, 1000)
        assert loss is None
    
    def test_generation(self, small_model):
        prompt = torch.randint(0, 1000, (1, 10))
        generated = small_model.generate(prompt, max_new_tokens=5, temperature=0.5)
        assert generated.shape == (1, 15)
    
    def test_generation_with_stop(self, small_model):
        prompt = torch.tensor([[1, 2, 3]])
        generated = small_model.generate(
            prompt, max_new_tokens=20, 
            stop_tokens=[100]  # Unlikely to hit
        )
        assert generated.shape[1] >= 3
    
    def test_weight_tying(self):
        config = LLaMAConfig(dim=128, n_layers=1, n_heads=4, vocab_size=1000, tie_weights=True)
        model = LLaMA(config)
        assert model.output.weight is model.tok_embeddings.weight
    
    def test_from_preset(self):
        cfg = LLAMA_CONFIGS["7B"]
        assert cfg.dim == 4096
        assert cfg.n_layers == 32
        assert cfg.n_heads == 32

class TestLoss:
    def test_llama_loss(self):
        logits = torch.randn(2, 10, 1000)
        targets = torch.randint(0, 1000, (2, 10))
        loss = llama_loss(logits, targets)
        assert loss.ndim == 0
        assert loss.item() > 0
    
    def test_ignore_index(self):
        logits = torch.randn(2, 10, 1000)
        targets = torch.full((2, 10), -1)
        loss = llama_loss(logits, targets)
        # All ignored -> loss should be 0 (or NaN, depends on PyTorch version)
        # Just check it runs without error
        assert loss.ndim == 0


class TestIntegration:
    def test_train_step(self):
        """Full training step works."""
        config = LLaMAConfig(dim=256, n_layers=2, n_heads=4, vocab_size=1000)
        model = LLaMA(config)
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
        """Model works in eval mode."""
        small_model.eval()
        x = torch.randint(0, 1000, (1, 16))
        with torch.no_grad():
            logits, _ = small_model(x)
        assert logits.shape == (1, 16, 1000)
    
    def test_gradient_flow(self, small_model):
        """Gradients flow through all layers."""
        x = torch.randint(0, 1000, (2, 16))
        targets = x.clone()
        logits, loss = small_model(x, targets=targets)
        loss.backward()
        
        # Check all parameters have gradients
        for name, param in small_model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
            assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])