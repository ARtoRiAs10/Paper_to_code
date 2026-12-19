"""
Tests for Ring Attention implementation.
Run with: pytest test_ring_attention.py -v
"""
import pytest
import torch
import torch.nn.functional as F
import math

from ring_attention import (
    RingAttention,
    BlockwiseAttention,
    ring_attention_forward,
)


class TestBlockwiseAttention:
    def test_forward_shape(self):
        attn = BlockwiseAttention(d_model=256, n_heads=8, block_size=32)
        x = torch.randn(2, 128, 256)
        out = attn(x)
        assert out.shape == (2, 128, 256)
    
    def test_matches_standard_attention(self):
        attn = BlockwiseAttention(d_model=128, n_heads=4, block_size=32)
        x = torch.randn(2, 64, 128)
        
        out = attn(x)
        
        # Standard attention reference
        B, L, D = x.shape
        Q = attn.wq(x).view(B, L, 4, 32).transpose(1, 2)
        K = attn.wk(x).view(B, L, 4, 32).transpose(1, 2)
        V = attn.wv(x).view(B, L, 4, 32).transpose(1, 2)
        
        scale = 1.0 / math.sqrt(32)
        scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
        mask = torch.tril(torch.ones(L, L, dtype=torch.bool))
        scores = scores.masked_fill(~mask, -float("inf"))
        ref = torch.matmul(F.softmax(scores, dim=-1), V)
        ref = ref.transpose(1, 2).contiguous().view(B, L, D)
        ref = attn.wo(ref)
        
        diff = (out - ref).abs().max().item()
        assert diff < 1e-4, f"Max diff: {diff}"
    
    def test_different_block_sizes(self):
        for bs in [16, 32, 64]:
            attn = BlockwiseAttention(d_model=64, n_heads=2, block_size=bs)
            x = torch.randn(1, 64, 64)
            out = attn(x)
            assert out.shape == (1, 64, 64)


class TestRingAttention:
    def test_forward_shape(self):
        ring_attn = RingAttention(d_model=256, n_heads=8, ring_size=4)
        x = torch.randn(2, 128, 256)
        out = ring_attn(x, x, x)
        assert out.shape == (2, 128, 256)
    
    def test_ring_size_1(self):
        ring_attn = RingAttention(d_model=128, n_heads=4, ring_size=1)
        x = torch.randn(2, 64, 128)
        out = ring_attn(x, x, x)
        assert out.shape == (2, 64, 128)
    
    def test_different_ring_sizes(self):
        for ring_size in [1, 2, 4]:
            ring_attn = RingAttention(d_model=64, n_heads=2, ring_size=ring_size)
            x = torch.randn(1, 32, 64)
            out = ring_attn(x, x, x)
            assert out.shape == (1, 32, 64)


class TestRingAttentionForward:
    def test_shape(self):
        Q = torch.randn(2, 4, 32, 64)
        K = torch.randn(2, 4, 32, 64)
        V = torch.randn(2, 4, 32, 64)
        out = ring_attention_forward(Q, K, V, ring_size=1)
        assert out.shape == (2, 4, 32, 64)
    
    def test_matches_standard_attention(self):
        Q = torch.randn(2, 4, 32, 64)
        K = torch.randn(2, 4, 32, 64)
        V = torch.randn(2, 4, 32, 64)
        
        out = ring_attention_forward(Q, K, V, ring_size=1, causal=True)
        
        # Standard attention
        scale = 1.0 / math.sqrt(64)
        scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
        mask = torch.tril(torch.ones(32, 32, dtype=torch.bool))
        scores = scores.masked_fill(~mask, -float("inf"))
        ref = torch.matmul(F.softmax(scores, dim=-1), V)
        
        diff = (out - ref).abs().max().item()
        assert diff < 1e-5, f"Max diff: {diff}"
    
    def test_causal_vs_noncausal(self):
        Q = torch.randn(2, 4, 32, 64)
        K = torch.randn(2, 4, 32, 64)
        V = torch.randn(2, 4, 32, 64)
        
        out_causal = ring_attention_forward(Q, K, V, causal=True)
        out_non_causal = ring_attention_forward(Q, K, V, causal=False)
        
        assert not torch.allclose(out_causal, out_non_causal)


class TestIntegration:
    def test_gradients(self):
        attn = BlockwiseAttention(d_model=64, n_heads=2, block_size=16)
        x = torch.randn(1, 32, 64, requires_grad=True)
        
        out = attn(x)
        loss = out.sum()
        loss.backward()
        
        assert x.grad is not None
        assert attn.wq.weight.grad is not None
    
    def test_training_step(self):
        model = RingAttention(d_model=64, n_heads=2, ring_size=2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        
        x = torch.randn(2, 32, 64)
        target = torch.randn(2, 32, 64)
        
        optimizer.zero_grad()
        out = model(x, x, x)
        loss = F.mse_loss(out, target)
        loss.backward()
        optimizer.step()
        
        assert loss.item() > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])