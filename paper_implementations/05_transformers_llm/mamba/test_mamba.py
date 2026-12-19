"""
Tests for Mamba implementation.
Run with: pytest test_mamba.py -v
"""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mamba import (
    MambaConfig,
    Mamba,
    MambaMixer,
    MambaBlock,
    RMSNorm,
    selective_scan,
    MAMBA_CONFIGS,
    mamba_loss,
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


class TestSelectiveScan:
    def test_selective_scan_shapes(self):
        batch, seqlen, d_inner, d_state = 2, 16, 64, 16
        u = torch.randn(batch, seqlen, d_inner)
        delta = torch.randn(batch, seqlen, d_inner)
        A = torch.randn(d_inner, d_state)
        B = torch.randn(batch, seqlen, d_state)
        C = torch.randn(batch, seqlen, d_state)
        D = torch.randn(d_inner)
        z = torch.randn(batch, seqlen, d_inner)
        
        y, last_state = selective_scan(u, delta, A, B, C, D, z=z, return_last_state=True)
        
        assert y.shape == (batch, seqlen, d_inner)
        assert last_state.shape == (batch, d_inner, d_state)
    
    def test_selective_scan_no_gate(self):
        batch, seqlen, d_inner, d_state = 1, 8, 32, 8
        u = torch.randn(batch, seqlen, d_inner)
        delta = torch.randn(batch, seqlen, d_inner)
        A = -torch.ones(d_inner, d_state)  # Negative for stability
        B = torch.randn(batch, seqlen, d_state)
        C = torch.randn(batch, seqlen, d_state)
        D = torch.ones(d_inner)
        
        y, _ = selective_scan(u, delta, A, B, C, D, z=None)
        assert y.shape == (batch, seqlen, d_inner)
    
    def test_selective_scan_recurrent_equiv(self):
        """Test that recurrent and parallel modes give same result for single step."""
        batch, d_inner, d_state = 1, 16, 8
        u = torch.randn(batch, 1, d_inner)
        delta = torch.randn(batch, 1, d_inner)
        A = -torch.ones(d_inner, d_state)
        B = torch.randn(batch, 1, d_state)
        C = torch.randn(batch, 1, d_state)
        D = torch.ones(d_inner)
        z = torch.randn(batch, 1, d_inner)
        
        # Parallel (single step)
        y_par, state_par = selective_scan(u, delta, A, B, C, D, z=z, return_last_state=True)
        
        # Recurrent simulation (selective_scan applies softplus to delta by default)
        h = torch.zeros(batch, d_inner, d_state)
        delta_sp = F.softplus(delta)
        dA = torch.exp(delta_sp.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
        dB = delta_sp.unsqueeze(-1) * B.unsqueeze(2)
        h = dA.squeeze(1) * h + dB.squeeze(1) * u.unsqueeze(-1)
        y_rec = (C.unsqueeze(2) * h).sum(dim=-1) + D * u
        y_rec = y_rec * F.silu(z)
        
        assert torch.allclose(y_par, y_rec, atol=1e-4)
        assert torch.allclose(state_par, h, atol=1e-4)


class TestMambaMixer:
    def test_mixer_shape(self):
        config = MambaConfig(d_model=128, d_state=16, d_conv=4, expand=2, n_layers=1)
        mixer = MambaMixer(config)
        x = torch.randn(2, 16, 128)
        out = mixer(x)
        assert out.shape == (2, 16, 128)
    
    def test_mixer_conv1d(self):
        config = MambaConfig(d_model=64, d_state=8, d_conv=4, expand=2, n_layers=1)
        mixer = MambaMixer(config)
        # Conv1D should exist
        assert isinstance(mixer.conv1d, nn.Conv1d)
        assert mixer.conv1d.groups == config.d_inner  # Depthwise
    
    def test_mixer_parameters(self):
        config = MambaConfig(d_model=128, d_state=16, d_conv=4, expand=2)
        mixer = MambaMixer(config)
        
        # Check key parameters exist
        assert hasattr(mixer, 'A_log')
        assert hasattr(mixer, 'D')
        assert hasattr(mixer, 'dt_proj')
        assert hasattr(mixer, 'in_proj')
        assert hasattr(mixer, 'out_proj')
        
        # Check A_log shape
        assert mixer.A_log.shape == (config.d_inner, config.d_state)
        # Check D shape
        assert mixer.D.shape == (config.d_inner,)


class TestMambaBlock:
    def test_block_shape(self):
        config = MambaConfig(d_model=128, d_state=16, d_conv=4, expand=2)
        block = MambaBlock(config)
        x = torch.randn(2, 16, 128)
        out = block(x)
        assert out.shape == (2, 16, 128)
    
    def test_block_residual(self):
        config = MambaConfig(d_model=64, d_state=8, d_conv=4, expand=2)
        block = MambaBlock(config)
        x = torch.randn(1, 8, 64)
        out = block(x)
        # With residual, output should be different from input (mixer transforms)
        assert not torch.allclose(out, x)


class TestMambaConfig:
    def test_computed_properties(self):
        config = MambaConfig(d_model=256, expand=2, d_state=16)
        assert config.d_inner == 512
        assert config.dt_rank_val == 16  # ceil(256/16)
    
    def test_preset_configs(self):
        for name in ["130M", "370M", "790M", "1.4B", "2.8B", "7B"]:
            config = MAMBA_CONFIGS[name]
            assert config.d_model > 0
            assert config.n_layers > 0
            assert config.vocab_size == 50277
    
    def test_d_inner_calculation(self):
        config = MambaConfig(d_model=2560, expand=2)
        assert config.d_inner == 5120


@pytest.fixture
def small_model():
    config = MambaConfig(
        d_model=128,
        n_layers=2,
        vocab_size=1000,
        d_state=16,
        d_conv=4,
        expand=2,
    )
    return Mamba(config)


class TestMambaModel:
    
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
    
    def test_weight_tying(self):
        config = MambaConfig(d_model=128, n_layers=1, vocab_size=1000)
        model = Mamba(config)
        assert model.lm_head.weight is model.embedding.weight
    
    def test_from_preset(self):
        model = Mamba.from_pretrained_name("130M")
        assert model.config.d_model == 768
        assert model.config.n_layers == 24
    
    def test_recurrent_generation(self, small_model):
        """Test recurrent mode generation."""
        prompt = torch.randint(0, 1000, (1, 10))
        generated = small_model.generate(prompt, max_new_tokens=5, temperature=0.5)
        assert generated.shape == (1, 15)
    
    def test_inference_cache_allocation(self, small_model):
        cache = small_model.allocate_inference_cache(batch_size=2, max_seqlen=100)
        assert 'conv_state' in cache
        assert 'ssm_state' in cache
        assert cache['conv_state'].shape == (2, small_model.config.d_inner, small_model.config.d_conv - 1)
        assert cache['ssm_state'].shape == (2, small_model.config.d_inner, small_model.config.d_state)


class TestLoss:
    def test_mamba_loss(self):
        logits = torch.randn(2, 10, 1000)
        targets = torch.randint(0, 1000, (2, 10))
        loss = mamba_loss(logits, targets)
        assert loss.ndim == 0
        assert loss.item() > 0
    
    def test_ignore_index(self):
        logits = torch.randn(2, 10, 1000)
        targets = torch.full((2, 10), -1)
        loss = mamba_loss(logits, targets)
        assert loss.ndim == 0


class TestIntegration:
    def test_train_step(self):
        """Full training step works."""
        config = MambaConfig(d_model=256, n_layers=2, vocab_size=1000, d_state=16, d_conv=4, expand=2)
        model = Mamba(config)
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