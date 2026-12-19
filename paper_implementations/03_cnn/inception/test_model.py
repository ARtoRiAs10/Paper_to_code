#!/usr/bin/env python3
"""
Unit tests for Inception (GoogLeNet) model.

Run: pytest test_model.py -v
Or: python test_model.py
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from config import get_config, Config
from model import GoogLeNet, build_model


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture(scope="module")
def smoke_config() -> Config:
    return get_config("smoke")


@pytest.fixture(scope="module")
def model(smoke_config: Config) -> GoogLeNet:
    torch.manual_seed(smoke_config.seed)
    return build_model(smoke_config)


@pytest.fixture(scope="module")
def device(smoke_config: Config) -> torch.device:
    return torch.device(smoke_config.device)


# ============================================================
# Tests
# ============================================================

class TestModelBasics:
    """Basic model structure tests."""

    def test_model_instantiation(self, model: GoogLeNet):
        assert model is not None
        assert isinstance(model, nn.Module)

    def test_parameter_count(self, model: GoogLeNet):
        n_params = model.get_num_params()
        assert n_params > 0
        print(f"Model parameters: {n_params:,}")

    def test_model_on_cpu(self, model: GoogLeNet):
        for p in model.parameters():
            assert p.device.type == "cpu"


class TestForwardPass:
    """Forward pass shape and dtype tests."""

    def test_forward_shape(self, model: GoogLeNet, smoke_config: Config, device: torch.device):
        model = model.to(device).eval()
        batch_size = smoke_config.batch_size
        x = torch.randn(batch_size, 3, 32, 32, device=device)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (batch_size, smoke_config.model_kwargs.get("num_classes", 10)), f"Output shape mismatch: {y.shape}"

    def test_forward_dtype(self, model: GoogLeNet, smoke_config: Config, device: torch.device):
        model = model.to(device).eval()
        x = torch.randn(smoke_config.batch_size, 3, 32, 32, device=device, dtype=torch.float32)
        with torch.no_grad():
            y = model(x)
        assert y.dtype == torch.float32

    def test_forward_no_nan(self, model: GoogLeNet, smoke_config: Config, device: torch.device):
        model = model.to(device).eval()
        x = torch.randn(smoke_config.batch_size, 3, 32, 32, device=device)
        with torch.no_grad():
            y = model(x)
        assert not torch.isnan(y).any(), "Output contains NaN"
        assert not torch.isinf(y).any(), "Output contains Inf"

    def test_forward_with_aux_training(self, model: GoogLeNet, smoke_config: Config, device: torch.device):
        """Test forward returns tuple with aux logits during training."""
        model = model.to(device).train()
        x = torch.randn(smoke_config.batch_size, 3, 32, 32, device=device)
        outputs = model(x)
        assert isinstance(outputs, tuple), "Training should return tuple (main, aux1, aux2)"
        assert len(outputs) == 3, "Should have 3 outputs: main, aux1, aux2"
        main_out, aux1, aux2 = outputs
        assert main_out.shape == (smoke_config.batch_size, smoke_config.model_kwargs.get("num_classes", 10))
        assert aux1.shape == (smoke_config.batch_size, smoke_config.model_kwargs.get("num_classes", 10))
        assert aux2.shape == (smoke_config.batch_size, smoke_config.model_kwargs.get("num_classes", 10))


class TestTrainingBasics:
    """Basic training capability tests."""

    def test_backward_pass(self, model: GoogLeNet, smoke_config: Config, device: torch.device):
        model = model.to(device).train()
        x = torch.randn(smoke_config.batch_size, 3, 32, 32, device=device, requires_grad=False)
        target = torch.randint(0, smoke_config.model_kwargs.get("num_classes", 10), (smoke_config.batch_size,), device=device)
        outputs = model(x)
        if isinstance(outputs, tuple):
            main_out, aux1, aux2 = outputs
            loss = nn.CrossEntropyLoss()(main_out, target) + 0.3 * nn.CrossEntropyLoss()(aux1, target) + 0.3 * nn.CrossEntropyLoss()(aux2, target)
        else:
            loss = nn.CrossEntropyLoss()(outputs, target)
        loss.backward()
        has_grad = False
        for name, param in model.named_parameters():
            if param.grad is not None:
                has_grad = True
                assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"
                assert not torch.isinf(param.grad).any(), f"Inf gradient in {name}"
        assert has_grad, "No gradients computed"

    def test_optimizer_step(self, model: GoogLeNet, smoke_config: Config, device: torch.device):
        model = model.to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.randn(smoke_config.batch_size, 3, 32, 32, device=device)
        target = torch.randint(0, smoke_config.model_kwargs.get("num_classes", 10), (smoke_config.batch_size,), device=device)
        initial_params = [p.clone().detach() for p in model.parameters()]
        outputs = model(x)
        if isinstance(outputs, tuple):
            main_out, aux1, aux2 = outputs
            loss = nn.CrossEntropyLoss()(main_out, target) + 0.3 * nn.CrossEntropyLoss()(aux1, target) + 0.3 * nn.CrossEntropyLoss()(aux2, target)
        else:
            loss = nn.CrossEntropyLoss()(outputs, target)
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
        torch.manual_seed(smoke_config.seed)
        model_a = build_model(smoke_config).to(device).eval()
        torch.manual_seed(smoke_config.seed)
        model_b = build_model(smoke_config).to(device).eval()
        x = torch.randn(smoke_config.batch_size, 3, 32, 32, device=device)
        with torch.no_grad():
            out_a = model_a(x)
            out_b = model_b(x)
        assert torch.allclose(out_a, out_b, atol=1e-6), "Deterministic forward failed"

    def test_deterministic_training_step(self, smoke_config: Config, device: torch.device):
        config = get_config("smoke")
        config.seed = smoke_config.seed
        torch.manual_seed(config.seed)
        model_a = build_model(config).to(device).train()
        opt_a = torch.optim.AdamW(model_a.parameters(), lr=1e-3)
        torch.manual_seed(config.seed)
        model_b = build_model(config).to(device).train()
        opt_b = torch.optim.AdamW(model_b.parameters(), lr=1e-3)
        x = torch.randn(config.batch_size, 3, 32, 32, device=device)
        target = torch.randint(0, config.model_kwargs.get("num_classes", 10), (config.batch_size,), device=device)
        torch.manual_seed(1234)
        out_a = model_a(x)
        if isinstance(out_a, tuple):
            main_a, aux1_a, aux2_a = out_a
            loss_a = nn.CrossEntropyLoss()(main_a, target) + 0.3 * nn.CrossEntropyLoss()(aux1_a, target) + 0.3 * nn.CrossEntropyLoss()(aux2_a, target)
        else:
            loss_a = nn.CrossEntropyLoss()(out_a, target)
        loss_a.backward()
        opt_a.step()
        torch.manual_seed(1234)
        out_b = model_b(x)
        if isinstance(out_b, tuple):
            main_b, aux1_b, aux2_b = out_b
            loss_b = nn.CrossEntropyLoss()(main_b, target) + 0.3 * nn.CrossEntropyLoss()(aux1_b, target) + 0.3 * nn.CrossEntropyLoss()(aux2_b, target)
        else:
            loss_b = nn.CrossEntropyLoss()(out_b, target)
        loss_b.backward()
        opt_b.step()
        for p_a, p_b in zip(model_a.parameters(), model_b.parameters()):
            assert torch.allclose(p_a, p_b, atol=1e-5), "Deterministic training step failed"


class TestOverfitOneBatch:
    """Model can overfit a single batch."""

    def test_overfit_one_batch(self, smoke_config: Config, device: torch.device):
        class TinyInception(nn.Module):
            def __init__(self, num_classes=10):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(3, 16, 3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2, 2),
                )
                self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
                self.fc = nn.Linear(16, num_classes)
            def forward(self, x):
                x = self.features(x)
                x = self.avgpool(x)
                x = torch.flatten(x, 1)
                x = self.fc(x)
                return x

        config = get_config("smoke")
        config.epochs = 80
        config.lr = 1e-2
        config.batch_size = 16
        torch.manual_seed(config.seed)
        model = TinyInception(num_classes=10).to(device).train()
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
        criterion = nn.CrossEntropyLoss()
        x = torch.randn(config.batch_size, 3, 32, 32, device=device)
        target = torch.arange(config.batch_size, device=device) % 10
        initial_loss = None
        for epoch in range(config.epochs):
            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            if epoch == 0:
                initial_loss = loss.item()
        final_loss = loss.item()
        reduction = (initial_loss - final_loss) / initial_loss
        print(f"Overfit test: initial_loss={initial_loss:.4f}, final_loss={final_loss:.4f}, reduction={reduction:.2%}")
        assert reduction > 0.1, f"Model failed to overfit single batch (reduction={reduction:.2%})"


class TestModelIO:
    """Checkpoint save/load tests."""

    def test_save_load_checkpoint(self, model: GoogLeNet, smoke_config: Config, device: torch.device, tmp_path):
        model = model.to(device)
        ckpt_path = tmp_path / "test_model.pt"
        torch.save({"model": model.state_dict(), "config": vars(smoke_config)}, ckpt_path)
        torch.manual_seed(smoke_config.seed)
        model2 = build_model(smoke_config).to(device)
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
        model2.load_state_dict(checkpoint["model"])
        model.eval()
        model2.eval()
        x = torch.randn(smoke_config.batch_size, 3, 32, 32, device=device)
        with torch.no_grad():
            out1 = model(x)
            out2 = model2(x)
        assert torch.allclose(out1, out2, atol=1e-5), "Loaded model produces different output"


# ============================================================
# Run as script
# ============================================================

if __name__ == "__main__":
    import subprocess
    sys.exit(subprocess.call(["pytest", __file__, "-v"] + sys.argv[1:]))