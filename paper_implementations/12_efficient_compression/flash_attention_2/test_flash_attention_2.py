"""
Tests for FlashAttention-2 implementation.
Run with: pytest test_flash_attention_2.py -v
"""
import pytest
import torch
import torch.nn.functional as F
import math

from flash_attention_2 import (
    FlashAttention2,
    flash_attention_2,
    verify_flash_attention,
    OnlineSoftmax,
)


class TestOnlineSoftmax:
    def test_update(self):
        softmax = OnlineSoftmax()
        values = torch.tensor([[1.0, 2.0, 3.0]])
        scale = softmax.update(values)
        assert scale.shape == (1, 1)
        assert softmax.l.shape == (1, 1)
    
    def test_multiple_updates(self):
        softmax = OnlineSoftmax()
        softmax.update(torch.tensor([[1.0, 2.0]]))
        softmax.update(torch.tensor([[3.0, 4.0]]))
        # Should track running max
        assert softmax.m.item() == 4.0


class TestFlashAttentionCore:
    def test_matches_standard_attention_causal(self):
        """FlashAttention-2 should exactly match standard attention."""
        flash_out, ref_out, max_diff = verify_flash_attention(
            B=2, H=4, L=64, D=32, causal=True, block_size_q=16, block_size_k=16
        )
        assert max_diff < 1e-5, f"Max diff too large: {max_diff}"
    
    def test_matches_standard_attention_non_causal(self):
        """FlashAttention-2 should match non-causal attention."""
        flash_out, ref_out, max_diff = verify_flash_attention(
            B=2, H=4, L=64, D=32, causal=False, block_size_q=16, block_size_k=16
        )
        assert max_diff < 1e-5, f"Max diff too large: {max_diff}"
    
    def test_different_block_sizes(self):
        """All block sizes should give same result as standard attention."""
        for bq, bk in [(16, 16), (32, 32), (64, 64), (32, 64), (64, 32)]:
            _, _, max_diff = verify_flash_attention(
                B=1, H=2, L=128, D=32, causal=True, block_size_q=bq, block_size_k=bk
            )
            assert max_diff < 1e-5, f"Block size ({bq}, {bk}) failed: {max_diff}"
    
    def test_output_shape(self):
        Q = torch.randn(2, 4, 64, 32)
        K = torch.randn(2, 4, 64, 32)
        V = torch.randn(2, 4, 64, 32)
        
        out = flash_attention_2(Q, K, V, causal=True)
        assert out.shape == (2, 4, 64, 32)
    
    def test_scale_factor(self):
        Q = torch.randn(2, 4, 64, 32)
        K = torch.randn(2, 4, 64, 32)
        V = torch.randn(2, 4, 64, 32)
        
        out1 = flash_attention_2(Q, K, V, scale=1.0)
        out2 = flash_attention_2(Q, K, V, scale=0.5)
        assert not torch.allclose(out1, out2)


class TestFlashAttention2Module:
    def test_module_forward(self):
        attn = FlashAttention2(d_model=256, n_heads=8)
        q = torch.randn(2, 64, 256)
        k = torch.randn(2, 64, 256)
        v = torch.randn(2, 64, 256)
        
        out = attn(q, k, v)
        assert out.shape == (2, 64, 256)
    
    def test_module_causal(self):
        attn = FlashAttention2(d_model=128, n_heads=4)
        q = torch.randn(2, 32, 128)
        k = torch.randn(2, 32, 128)
        v = torch.randn(2, 32, 128)
        
        out_causal = attn(q, k, v, causal=True)
        out_non_causal = attn(q, k, v, causal=False)
        
        # Should be different
        assert not torch.allclose(out_causal, out_non_causal)
    
    def test_module_different_seq_lengths(self):
        """Cross-attention with different query and key lengths."""
        attn = FlashAttention2(d_model=128, n_heads=4)
        q = torch.randn(2, 32, 128)
        k = torch.randn(2, 64, 128)
        v = torch.randn(2, 64, 128)
        
        out = attn(q, k, v, causal=False)
        assert out.shape == (2, 32, 128)
    
    def test_module_gradients(self):
        attn = FlashAttention2(d_model=128, n_heads=4)
        q = torch.randn(2, 32, 128, requires_grad=True)
        k = torch.randn(2, 32, 128, requires_grad=True)
        v = torch.randn(2, 32, 128, requires_grad=True)
        
        out = attn(q, k, v)
        loss = out.sum()
        loss.backward()
        
        assert q.grad is not None
        assert k.grad is not None
        assert v.grad is not None
        assert attn.wq.weight.grad is not None


class TestIntegration:
    def test_training_step(self):
        model = FlashAttention2(d_model=128, n_heads=4)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        
        q = torch.randn(2, 32, 128)
        k = torch.randn(2, 32, 128)
        v = torch.randn(2, 32, 128)
        target = torch.randn(2, 32, 128)
        
        optimizer.zero_grad()
        out = model(q, k, v)
        loss = F.mse_loss(out, target)
        loss.backward()
        optimizer.step()
        
        assert loss.item() > 0
    
    def test_deterministic(self):
        attn = FlashAttention2(d_model=64, n_heads=4)
        attn.eval()
        
        q = torch.randn(1, 16, 64)
        k = torch.randn(1, 16, 64)
        v = torch.randn(1, 16, 64)
        
        with torch.no_grad():
            out1 = attn(q, k, v)
            out2 = attn(q, k, v)
        
        assert torch.allclose(out1, out2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])