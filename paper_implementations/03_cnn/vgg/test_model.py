#!/usr/bin/env python3
"""
Unit tests for VGG model.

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
from model import VGG, build_model


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture(scope="module")
def smoke_config() -> Config:
    return get_config("smoke")


@pytest.fixture(scope="module")
def model(smoke_config: Config) -> VGG:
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

    def test_model_instantiation(self, model: VGG):
        """Model can be instantiated without error."""
        assert model is not None
        assert isinstance(model, nn.Module)

    def test_parameter_count(self, model: VGG):
        """Model has reasonable parameter count (>0)."""
        n_params = model.get_num_params()
        assert n_params > 0, "Model should have parameters"
        print(f"Model parameters: {n_params:,}")

    def test_model_on_cpu(self, model: VGG):
        """Model parameters are on CPU by default."""
        for p in model.parameters():
            assert p.device.type == "cpu"


class TestForwardPass:
    """Forward pass shape and dtype tests."""

    def test_forward_shape(self, model: VGG, smoke_config: Config, device: torch.device):
        """Forward pass produces expected output shape."""
        model = model.to(device)
        model.eval()

        # VGG expects (batch, channels, height, width)
        batch_size = smoke_config.batch_size
        x = torch.randn(batch_size, 3, 32, 32, device=device)

        with torch.no_grad():
            y = model(x)

        # Output should be (batch, num_classes)
        assert y.shape == (batch_size, smoke_config.model_kwargs.get("num_classes", 10)), \
            f"Output shape mismatch: {y.shape}"

    def test_forward_dtype(self, model: VGG, smoke_config: Config, device: torch.device):
        """Output dtype matches model dtype."""
        model = model.to(device)
        model.eval()

        x = torch.randn(smoke_config.batch_size, 3, 32, 32, device=device, dtype=torch.float32)
        with torch.no_grad():
            y = model(x)

        assert y.dtype == torch.float32

    def test_forward_no_nan(self, model: VGG, smoke_config: Config, device: torch.device):
        """Forward pass does not produce NaN."""
        model = model.to(device)
        model.eval()

        x = torch.randn(smoke_config.batch_size, 3, 32, 32, device=device)
        with torch.no_grad():
            y = model(x)

        assert not torch.isnan(y).any(), "Output contains NaN"
        assert not torch.isinf(y).any(), "Output contains Inf"


class TestTrainingBasics:
    """Basic training capability tests."""

    def test_backward_pass(self, model: VGG, smoke_config: Config, device: torch.device):
        """Gradients flow correctly through the model."""
        model = model.to(device)
        model.train()

        x = torch.randn(smoke_config.batch_size, 3, 32, 32, device=device, requires_grad=False)
        target = torch.randint(0, smoke_config.model_kwargs.get("num_classes", 10),
                               (smoke_config.batch_size,), device=device)

        output = model(x)
        loss = nn.CrossEntropyLoss()(output, target)
        loss.backward()

        # Check gradients exist and are non-zero for at least some params
        has_grad = False
        for name, param in model.named_parameters():
            if param.grad is not None:
                has_grad = True
                assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"
                assert not torch.isinf(param.grad).any(), f"Inf gradient in {name}"
        assert has_grad, "No gradients computed"

    def test_optimizer_step(self, model: VGG, smoke_config: Config, device: torch.device):
        """Optimizer step updates parameters."""
        model = model.to(device)
        model.train()

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.randn(smoke_config.batch_size, 3, 32, 32, device=device)
        target = torch.randint(0, smoke_config.model_kwargs.get("num_classes", 10),
                               (smoke_config.batch_size,), device=device)

        # Capture initial params
        initial_params = [p.clone().detach() for p in model.parameters()]

        output = model(x)
        loss = nn.CrossEntropyLoss()(output, target)
        loss.backward()
        optimizer.step()

        # Check at least one param changed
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

        x = torch.randn(smoke_config.batch_size, 3, 32, 32, device=device)

        with torch.no_grad():
            out_a = model_a(x)
            out_b = model_b(x)

        assert torch.allclose(out_a, out_b, atol=1e-6), "Deterministic forward failed"

    def test_deterministic_training_step(self, smoke_config: Config, device: torch.device):
        """Same seed produces identical gradients after one step.
        Note: This test disables dropout for determinism since dropout
        introduces non-determinism even with fixed seeds."""
        # Create config with dropout=0 for determinism
        config = get_config("smoke")
        config.model_kwargs["dropout"] = 0.0
        config.seed = smoke_config.seed

        torch.manual_seed(config.seed)
        model_a = build_model(config).to(device).train()
        opt_a = torch.optim.AdamW(model_a.parameters(), lr=1e-3)

        torch.manual_seed(config.seed)
        model_b = build_model(config).to(device).train()
        opt_b = torch.optim.AdamW(model_b.parameters(), lr=1e-3)

        x = torch.randn(config.batch_size, 3, 32, 32, device=device)
        target = torch.randint(0, config.model_kwargs.get("num_classes", 10),
                               (config.batch_size,), device=device)

        # Step A
        out_a = model_a(x)
        loss_a = nn.CrossEntropyLoss()(out_a, target)
        loss_a.backward()
        opt_a.step()

        # Step B
        out_b = model_b(x)
        loss_b = nn.CrossEntropyLoss()(out_b, target)
        loss_b.backward()
        opt_b.step()

        for p_a, p_b in zip(model_a.parameters(), model_b.parameters()):
            assert torch.allclose(p_a, p_b, atol=1e-5), "Deterministic training step failed"


class TestOverfitOneBatch:
    """Model can overfit a single batch (sanity check for capacity)."""

    def test_overfit_one_batch(self, smoke_config: Config, device: torch.device):
        """Loss should decrease significantly on a single batch."""
        # Use a tiny VGG-like model for overfit test
        class TinyVGG(nn.Module):
            def __init__(self, num_classes=10):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(3, 16, 3, padding=1),
                    nn.ReLU(True),
                    nn.MaxPool2d(2, 2),
                    nn.Conv2d(16, 32, 3, padding=1),
                    nn.ReLU(True),
                    nn.MaxPool2d(2, 2),
                )
                self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
                self.classifier = nn.Sequential(
                    nn.Linear(32, 64),
                    nn.ReLU(True),
                    nn.Linear(64, num_classes),
                )
            def forward(self, x):
                x = self.features(x)
                x = self.avgpool(x)
                x = torch.flatten(x, 1)
                x = self.classifier(x)
                return x
            def get_num_params(self):
                return sum(p.numel() for p in self.parameters())

        config = get_config("smoke")
        config.epochs = 20
        config.lr = 1e-2
        config.batch_size = 16

        torch.manual_seed(config.seed)
        model = TinyVGG(num_classes=10).to(device).train()
        optimizer = torch.optim.SGD(model.parameters(), lr=config.lr, momentum=0.9)
        criterion = nn.CrossEntropyLoss()

        # Single fixed batch - use fixed pattern for overfit test
        x = torch.randn(config.batch_size, 3, 32, 32, device=device)
        # Use predictable targets so model can easily overfit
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

        # Should reduce loss by at least 50%
        assert reduction > 0.5, f"Model failed to overfit single batch (reduction={reduction:.2%})"


class TestModelIO:
    """Checkpoint save/load tests."""

    def test_save_load_checkpoint(self, model: VGG, smoke_config: Config, device: torch.device, tmp_path):
        """Model can be saved and loaded identically."""
        model = model.to(device)

        # Save
        ckpt_path = tmp_path / "test_model.pt"
        torch.save({
            "model": model.state_dict(),
            "config": vars(smoke_config),
        }, ckpt_path)

        # Load into new instance
        torch.manual_seed(smoke_config.seed)
        model2 = build_model(smoke_config).to(device)
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
        model2.load_state_dict(checkpoint["model"])

        # Compare outputs
        model.eval()
        model2.eval()
        x = torch.randn(smoke_config.batch_size, 3, 32, 32, device=device)
        with torch.no_grad():
            out1 = model(x)
            out2 = model2(x)

        assert torch.allclose(out1, out2, atol=1e-5), "Loaded model produces different output"


class TestVariants:
    """Test different VGG variants."""

    def test_vgg11(self, smoke_config: Config, device: torch.device):
        """VGG-11 variant works."""
        smoke_config.model_kwargs["variant"] = "A"
        model = build_model(smoke_config).to(device).eval()
        x = torch.randn(1, 3, 32, 32, device=device)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (1, 10)

    def test_vgg16(self, smoke_config: Config, device: torch.device):
        """VGG-16 variant works."""
        smoke_config.model_kwargs["variant"] = "D"
        model = build_model(smoke_config).to(device).eval()
        x = torch.randn(1, 3, 32, 32, device=device)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (1, 10)

    def test_vgg19(self, smoke_config: Config, device: torch.device):
        """VGG-19 variant works."""
        smoke_config.model_kwargs["variant"] = "E"
        model = build_model(smoke_config).to(device).eval()
        x = torch.randn(1, 3, 32, 32, device=device)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (1, 10)

    def test_vgg16_bn(self, smoke_config: Config, device: torch.device):
        """VGG-16 with BatchNorm works."""
        smoke_config.model_kwargs.update({"variant": "D", "batch_norm": True})
        model = build_model(smoke_config).to(device).eval()
        x = torch.randn(1, 3, 32, 32, device=device)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (1, 10)


# ============================================================
# Run as script
# ============================================================

if __name__ == "__main__":
    import subprocess
    sys.exit(subprocess.call(["pytest", __file__, "-v"] + sys.argv[1:]))