"""
Tests for Mixture-of-Depths implementation.
"""
import pytest
import torch
import torch.nn as nn

from mixture_of_depths import (
    MoDConfig, MoDModel, MoDBlock, MoDRouter, TransformerBlock, RMSNorm,
)


class TestRMSNorm:
    def test_shape(self):
        n = RMSNorm(64)
        x = torch.randn(2, 8, 64)
        assert n(x).shape == x.shape


class TestMoDRouter:
    def test_selects_capacity_fraction(self):
        router = MoDRouter(64, capacity_factor=0.5)
        x = torch.randn(2, 32, 64)
        mask, logits, loss = router(x, aux_loss=True)
        assert mask.shape == (2, 32)
        assert mask.sum().item() == 32  # 16 per batch * 2
        assert logits.shape == (2, 32)

    def test_capacity_factor_quarter(self):
        router = MoDRouter(64, capacity_factor=0.25)
        x = torch.randn(2, 16, 64)
        mask, _, _ = router(x, aux_loss=False)
        assert mask.sum().item() == 8


class TestMoDBlock:
    def test_shape_and_aux(self):
        cfg = MoDConfig(dim=64, n_layers=1, n_heads=4, vocab_size=100)
        block = MoDBlock(cfg)
        block.train()
        x = torch.randn(2, 16, 64)
        out, aux = block(x)
        assert out.shape == (2, 16, 64)
        assert aux is not None

    def test_eval_aux_none(self):
        cfg = MoDConfig(dim=64, n_layers=1, n_heads=4, vocab_size=100)
        block = MoDBlock(cfg).eval()
        x = torch.randn(2, 16, 64)
        out, aux = block(x)
        assert out.shape == (2, 16, 64)
        assert aux is None


class TestMoDModel:
    def test_forward_and_loss(self):
        cfg = MoDConfig(dim=64, n_layers=2, n_heads=4, vocab_size=100, max_seq_len=32)
        model = MoDModel(cfg)
        x = torch.randint(0, 100, (2, 16))
        logits, loss, aux = model(x, targets=x)
        assert logits.shape == (2, 16, 100)
        assert loss is not None
        assert aux is not None

    def test_training_step(self):
        cfg = MoDConfig(dim=64, n_layers=2, n_heads=4, vocab_size=100, max_seq_len=32)
        model = MoDModel(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.randint(0, 100, (2, 16))
        opt.zero_grad()
        logits, loss, _ = model(x, targets=x)
        loss.backward()
        opt.step()
        assert loss.item() > 0

    def test_half_compute(self):
        cfg = MoDConfig(dim=64, n_layers=2, n_heads=4, vocab_size=100,
                        max_seq_len=32, capacity_factor=0.5)
        model = MoDModel(cfg)
        assert model.get_active_params_per_block() == 0.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])