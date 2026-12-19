#!/usr/bin/env python3
"""
Unit tests for Transformer model.

Run: pytest test_model.py -v
Or: python test_model.py
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import pytest
import importlib.util

# Load config module directly
config_path = Path(__file__).parent / "config.py"
spec = importlib.util.spec_from_file_location("config", config_path)
config_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config_module)
get_config = config_module.get_config
Config = config_module.Config

# Load model module directly
model_path = Path(__file__).parent / "model.py"
spec = importlib.util.spec_from_file_location("model", model_path)
model_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model_module)
Transformer = model_module.Transformer
build_model = model_module.build_model
MultiHeadAttention = model_module.MultiHeadAttention
PositionWiseFFN = model_module.PositionWiseFFN
EncoderLayer = model_module.EncoderLayer
DecoderLayer = model_module.DecoderLayer


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture(scope="module")
def smoke_config() -> Config:
    return get_config("smoke")


@pytest.fixture(scope="module")
def model(smoke_config: Config) -> Transformer:
    torch.manual_seed(smoke_config.seed)
    return build_model(smoke_config)


@pytest.fixture(scope="module")
def device(smoke_config: Config) -> torch.device:
    return torch.device(smoke_config.device)


# ============================================================
# Component Tests
# ============================================================

class TestMultiHeadAttention:
    """Tests for MultiHeadAttention."""

    def test_attention_shape(self, device):
        d_model = 128
        num_heads = 4
        batch_size = 2
        seq_len = 10
        
        attn = MultiHeadAttention(d_model, num_heads).to(device)
        x = torch.randn(batch_size, seq_len, d_model, device=device)
        
        output, weights = attn(x, x, x)
        assert output.shape == (batch_size, seq_len, d_model)
        assert weights.shape == (batch_size, num_heads, seq_len, seq_len)

    def test_attention_mask(self, device):
        d_model = 64
        num_heads = 2
        batch_size = 2
        seq_len = 8
        
        attn = MultiHeadAttention(d_model, num_heads).to(device)
        x = torch.randn(batch_size, seq_len, d_model, device=device)
        
        # Causal mask
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).bool()
        mask = mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, seq_len)
        
        output, weights = attn(x, x, x, mask=mask)
        assert output.shape == (batch_size, seq_len, d_model)
        # Check that attention to future positions is zero
        assert torch.allclose(weights[:, :, 0, 1:], torch.zeros_like(weights[:, :, 0, 1:]), atol=1e-4)


class TestPositionWiseFFN:
    """Tests for Position-wise FFN."""

    def test_ffn_shape(self, device):
        d_model = 128
        d_ff = 512
        batch_size = 2
        seq_len = 10
        
        ffn = PositionWiseFFN(d_model, d_ff).to(device)
        x = torch.randn(batch_size, seq_len, d_model, device=device)
        
        output = ffn(x)
        assert output.shape == (batch_size, seq_len, d_model)


class TestEncoderDecoderLayers:
    """Tests for Encoder/Decoder layers."""

    def test_encoder_layer(self, device):
        d_model = 128
        num_heads = 4
        d_ff = 512
        batch_size = 2
        seq_len = 10
        
        layer = EncoderLayer(d_model, num_heads, d_ff).to(device)
        x = torch.randn(batch_size, seq_len, d_model, device=device)
        
        output = layer(x)
        assert output.shape == (batch_size, seq_len, d_model)

    def test_decoder_layer(self, device):
        d_model = 128
        num_heads = 4
        d_ff = 512
        batch_size = 2
        seq_len = 10
        
        layer = DecoderLayer(d_model, num_heads, d_ff).to(device)
        x = torch.randn(batch_size, seq_len, d_model, device=device)
        enc_output = torch.randn(batch_size, seq_len, d_model, device=device)
        
        output = layer(x, enc_output)
        assert output.shape == (batch_size, seq_len, d_model)


# ============================================================
# Full Model Tests
# ============================================================

class TestModelBasics:
    """Basic model structure tests."""

    def test_model_instantiation(self, model: Transformer):
        """Model can be instantiated without error."""
        assert model is not None
        assert isinstance(model, nn.Module)

    def test_parameter_count(self, model: Transformer):
        """Model has reasonable parameter count (>0)."""
        n_params = model.get_num_params()
        assert n_params > 0, "Model should have parameters"
        print(f"Model parameters: {n_params:,}")

    def test_model_on_cpu(self, model: Transformer):
        """Model parameters are on CPU by default."""
        for p in model.parameters():
            assert p.device.type == "cpu"


class TestForwardPass:
    """Forward pass shape and dtype tests."""

    def test_forward_shape(self, model: Transformer, smoke_config: Config, device: torch.device):
        """Forward pass produces expected output shape."""
        model = model.to(device)
        model.eval()

        batch_size = smoke_config.batch_size
        src = torch.randint(0, smoke_config.src_vocab_size, (batch_size, smoke_config.max_seq_len), device=device)
        tgt = torch.randint(0, smoke_config.tgt_vocab_size, (batch_size, smoke_config.max_seq_len), device=device)

        with torch.no_grad():
            logits = model(src, tgt)

        assert logits.shape == (batch_size, smoke_config.max_seq_len, smoke_config.tgt_vocab_size)

    def test_forward_dtype(self, model: Transformer, smoke_config: Config, device: torch.device):
        """Output dtype matches model dtype."""
        model = model.to(device)
        model.eval()

        src = torch.randint(0, smoke_config.src_vocab_size, (smoke_config.batch_size, smoke_config.max_seq_len), device=device)
        tgt = torch.randint(0, smoke_config.tgt_vocab_size, (smoke_config.batch_size, smoke_config.max_seq_len), device=device)
        
        with torch.no_grad():
            logits = model(src, tgt)

        assert logits.dtype == torch.float32

    def test_forward_no_nan(self, model: Transformer, smoke_config: Config, device: torch.device):
        """Forward pass does not produce NaN."""
        model = model.to(device)
        model.eval()

        src = torch.randint(0, smoke_config.src_vocab_size, (smoke_config.batch_size, smoke_config.max_seq_len), device=device)
        tgt = torch.randint(0, smoke_config.tgt_vocab_size, (smoke_config.batch_size, smoke_config.max_seq_len), device=device)
        
        with torch.no_grad():
            logits = model(src, tgt)

        assert not torch.isnan(logits).any(), "Output contains NaN"
        assert not torch.isinf(logits).any(), "Output contains Inf"

    def test_encode_decode_separately(self, model: Transformer, smoke_config: Config, device: torch.device):
        """Test encode/decode methods separately."""
        model = model.to(device)
        model.eval()

        src = torch.randint(0, smoke_config.src_vocab_size, (smoke_config.batch_size, smoke_config.max_seq_len), device=device)
        tgt = torch.randint(0, smoke_config.tgt_vocab_size, (smoke_config.batch_size, smoke_config.max_seq_len), device=device)

        with torch.no_grad():
            enc_output = model.encode(src)
            dec_output = model.decode(tgt, enc_output)
            logits = model.fc_out(dec_output)

        assert logits.shape == (smoke_config.batch_size, smoke_config.max_seq_len, smoke_config.tgt_vocab_size)


class TestTrainingBasics:
    """Basic training capability tests."""

    def test_backward_pass(self, model: Transformer, smoke_config: Config, device: torch.device):
        """Gradients flow correctly through the model."""
        model = model.to(device)
        model.train()

        src = torch.randint(0, smoke_config.src_vocab_size, (smoke_config.batch_size, smoke_config.max_seq_len), device=device)
        tgt = torch.randint(0, smoke_config.tgt_vocab_size, (smoke_config.batch_size, smoke_config.max_seq_len), device=device)
        tgt_input = tgt[:, :-1]
        tgt_target = tgt[:, 1:]

        logits = model(src, tgt_input)
        loss = nn.CrossEntropyLoss(ignore_index=0)(
            logits.reshape(-1, logits.size(-1)),
            tgt_target.reshape(-1)
        )
        loss.backward()

        has_grad = False
        for name, param in model.named_parameters():
            if param.grad is not None:
                has_grad = True
                assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"
                assert not torch.isinf(param.grad).any(), f"Inf gradient in {name}"
        assert has_grad, "No gradients computed"

    def test_optimizer_step(self, model: Transformer, smoke_config: Config, device: torch.device):
        """Optimizer step updates parameters."""
        model = model.to(device)
        model.train()

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        src = torch.randint(0, smoke_config.src_vocab_size, (smoke_config.batch_size, smoke_config.max_seq_len), device=device)
        tgt = torch.randint(0, smoke_config.tgt_vocab_size, (smoke_config.batch_size, smoke_config.max_seq_len), device=device)
        tgt_input = tgt[:, :-1]
        tgt_target = tgt[:, 1:]

        initial_params = [p.clone().detach() for p in model.parameters()]

        logits = model(src, tgt_input)
        loss = nn.CrossEntropyLoss(ignore_index=0)(
            logits.reshape(-1, logits.size(-1)),
            tgt_target.reshape(-1)
        )
        loss.backward()
        optimizer.step()

        changed = False
        for p_init, p_now in zip(initial_params, model.parameters()):
            if not torch.allclose(p_init, p_now):
                changed = True
                break
        assert changed, "Parameters did not change after optimizer step"


class TestDeterminism:
    """Reproducibility tests."""

    def test_deterministic_forward(self, smoke_config: Config, device: torch.device):
        """Same seed produces identical outputs."""
        torch.manual_seed(smoke_config.seed)
        model_a = build_model(smoke_config).to(device).eval()

        torch.manual_seed(smoke_config.seed)
        model_b = build_model(smoke_config).to(device).eval()

        src = torch.randint(0, smoke_config.src_vocab_size, (smoke_config.batch_size, smoke_config.max_seq_len), device=device)
        tgt = torch.randint(0, smoke_config.tgt_vocab_size, (smoke_config.batch_size, smoke_config.max_seq_len), device=device)

        with torch.no_grad():
            out_a = model_a(src, tgt)
            out_b = model_b(src, tgt)

        assert torch.allclose(out_a, out_b, atol=1e-6), "Deterministic forward failed"

    def test_deterministic_training_step(self, smoke_config: Config, device: torch.device):
        """Same seed produces identical gradients after one step."""
        torch.manual_seed(smoke_config.seed)
        model_a = build_model(smoke_config).to(device).train()
        opt_a = torch.optim.AdamW(model_a.parameters(), lr=1e-3)

        torch.manual_seed(smoke_config.seed)
        model_b = build_model(smoke_config).to(device).train()
        opt_b = torch.optim.AdamW(model_b.parameters(), lr=1e-3)

        src = torch.randint(0, smoke_config.src_vocab_size, (smoke_config.batch_size, smoke_config.max_seq_len), device=device)
        tgt = torch.randint(0, smoke_config.tgt_vocab_size, (smoke_config.batch_size, smoke_config.max_seq_len), device=device)
        tgt_input = tgt[:, :-1]
        tgt_target = tgt[:, 1:]

        # Step A (reseed so dropout masks match for both models)
        torch.manual_seed(1234)
        logits_a = model_a(src, tgt_input)
        loss_a = nn.CrossEntropyLoss(ignore_index=0)(
            logits_a.reshape(-1, logits_a.size(-1)),
            tgt_target.reshape(-1)
        )
        loss_a.backward()
        opt_a.step()

        # Step B
        torch.manual_seed(1234)
        logits_b = model_b(src, tgt_input)
        loss_b = nn.CrossEntropyLoss(ignore_index=0)(
            logits_b.reshape(-1, logits_b.size(-1)),
            tgt_target.reshape(-1)
        )
        loss_b.backward()
        opt_b.step()

        for p_a, p_b in zip(model_a.parameters(), model_b.parameters()):
            assert torch.allclose(p_a, p_b, atol=1e-5), "Deterministic training step failed"


class TestOverfitOneBatch:
    """Model can overfit a single batch (sanity check for capacity)."""

    def test_overfit_one_batch(self, smoke_config: Config, device: torch.device):
        """Loss should decrease significantly on a single batch."""
        config = get_config("smoke")
        config.epochs = 150
        config.lr = 3e-3

        torch.manual_seed(config.seed)
        model = build_model(config).to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
        criterion = nn.CrossEntropyLoss(ignore_index=0)

        # Single fixed batch
        src = torch.randint(0, config.src_vocab_size, (config.batch_size, config.max_seq_len), device=device)
        tgt = torch.randint(0, config.tgt_vocab_size, (config.batch_size, config.max_seq_len), device=device)
        tgt_input = tgt[:, :-1]
        tgt_target = tgt[:, 1:]

        initial_loss = None
        for epoch in range(config.epochs):
            optimizer.zero_grad()
            logits = model(src, tgt_input)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_target.reshape(-1))
            loss.backward()
            optimizer.step()

            if epoch == 0:
                initial_loss = loss.item()

        final_loss = loss.item()
        reduction = (initial_loss - final_loss) / initial_loss
        print(f"Overfit test: initial_loss={initial_loss:.4f}, final_loss={final_loss:.4f}, reduction={reduction:.2%}")

        assert reduction > 0.3, f"Model failed to overfit single batch (reduction={reduction:.2%})"


class TestModelIO:
    """Checkpoint save/load tests."""

    def test_save_load_checkpoint(self, model: Transformer, smoke_config: Config, device: torch.device, tmp_path):
        """Model can be saved and loaded identically."""
        model = model.to(device)

        ckpt_path = tmp_path / "test_model.pt"
        torch.save({
            "model": model.state_dict(),
            "config": vars(smoke_config),
        }, ckpt_path)

        torch.manual_seed(smoke_config.seed)
        model2 = build_model(smoke_config).to(device)
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
        model2.load_state_dict(checkpoint["model"])

        model.eval()
        model2.eval()
        src = torch.randint(0, smoke_config.src_vocab_size, (smoke_config.batch_size, smoke_config.max_seq_len), device=device)
        tgt = torch.randint(0, smoke_config.tgt_vocab_size, (smoke_config.batch_size, smoke_config.max_seq_len), device=device)
        
        with torch.no_grad():
            out1 = model(src, tgt)
            out2 = model2(src, tgt)

        assert torch.allclose(out1, out2, atol=1e-5), "Loaded model produces different output"


class TestMasks:
    """Mask generation tests."""

    def test_src_mask(self, model: Transformer, smoke_config: Config, device: torch.device):
        """Source mask has correct shape and values."""
        model = model.to(device)
        src = torch.randint(0, smoke_config.src_vocab_size, (smoke_config.batch_size, smoke_config.max_seq_len), device=device)
        src[0, -5:] = 0  # Add padding
        
        mask = model.make_src_mask(src)
        assert mask.shape == (smoke_config.batch_size, 1, 1, smoke_config.max_seq_len)
        assert mask[0, 0, 0, -1] == False  # Padded position should be False
        assert mask[0, 0, 0, 0] == True    # Non-padded should be True

    def test_tgt_mask(self, model: Transformer, smoke_config: Config, device: torch.device):
        """Target mask is causal and handles padding."""
        model = model.to(device)
        tgt = torch.randint(1, smoke_config.tgt_vocab_size, (smoke_config.batch_size, smoke_config.max_seq_len), device=device)
        
        mask = model.make_tgt_mask(tgt)
        assert mask.shape == (smoke_config.batch_size, 1, smoke_config.max_seq_len, smoke_config.max_seq_len)
        
        # Check causal property: position i can only attend to positions <= i
        for i in range(smoke_config.max_seq_len):
            for j in range(smoke_config.max_seq_len):
                if j > i:
                    assert mask[0, 0, i, j] == False, f"Causal mask violated at ({i}, {j})"
                else:
                    assert mask[0, 0, i, j] == True, f"Causal mask should allow ({i}, {j})"


# ============================================================
# Run as script
# ============================================================

if __name__ == "__main__":
    import subprocess
    sys.exit(subprocess.call(["pytest", __file__, "-v"] + sys.argv[1:]))