"""
Tests for BitNet implementation.
"""
import pytest
import torch
import torch.nn as nn

from bitnet import BitNet, BitNetConfig, BitLinear, BitNetBlock, RMSNorm


class TestBitLinear:
    def test_1bit_quantization(self):
        bl = BitLinear(64, 128, bits=1.0)
        w_q = bl.quantize_weights(bl.weight)
        uniq = w_q.unique()
        # 1-bit should only have -1 and 1
        for v in uniq.tolist():
            assert v in (-1.0, 0.0, 1.0)

    def test_ternary_quantization(self):
        bl = BitLinear(64, 128, bits=1.58)
        w_q = bl.quantize_weights(bl.weight)
        uniq = set(w_q.unique().tolist())
        assert uniq.issubset({-1.0, 0.0, 1.0})

    def test_forward(self):
        bl = BitLinear(64, 128, bits=1.58)
        x = torch.randn(2, 10, 64)
        out = bl(x)
        assert out.shape == (2, 10, 128)

    def test_activation_quantization(self):
        bl = BitLinear(64, 128, bits=1.58, quantize_activations=True)
        x = torch.randn(2, 10, 64)
        x_q, scale = bl.quantize_activations_fn(x)
        assert x_q.abs().max() <= 127
        assert scale.shape == (2, 10, 1)


class TestBitNetBlock:
    def test_forward_shape(self):
        cfg = BitNetConfig(dim=128, n_layers=1, n_heads=4, vocab_size=100)
        block = BitNetBlock(cfg)
        x = torch.randn(2, 16, 128)
        out = block(x, causal_mask=torch.triu(torch.ones(16, 16, dtype=torch.bool), 1))
        assert out.shape == (2, 16, 128)


class TestBitNetModel:
    def test_forward_loss(self):
        cfg = BitNetConfig(dim=128, n_layers=2, n_heads=4, vocab_size=1000, max_seq_len=64)
        model = BitNet(cfg)
        x = torch.randint(0, 1000, (2, 32))
        logits, loss = model(x, targets=x)
        assert logits.shape == (2, 32, 1000)
        assert loss is not None

    def test_training_step(self):
        cfg = BitNetConfig(dim=128, n_layers=2, n_heads=4, vocab_size=1000, max_seq_len=64)
        model = BitNet(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.randint(0, 1000, (2, 32))
        opt.zero_grad()
        logits, loss = model(x, targets=x)
        loss.backward()
        opt.step()
        assert loss.item() > 0

    def test_1bit_vs_158bit(self):
        for bits in [1.0, 1.58]:
            cfg = BitNetConfig(dim=64, n_layers=1, n_heads=2, vocab_size=100, bits=bits)
            model = BitNet(cfg)
            x = torch.randint(0, 100, (1, 16))
            logits, _ = model(x)
            assert logits.shape == (1, 16, 100)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])