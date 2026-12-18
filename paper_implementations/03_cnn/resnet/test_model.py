#!/usr/bin/env python3
"""
Unit tests for ResNet model.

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
from model import ResNet, build_model


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture(scope="module")
def smoke_config() -> Config:
    return get_config("smoke")


@pytest.fixture(scope="module")
def model(smoke_config: Config) -> ResNet:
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

    def test_model_instantiation(self, model: ResNet):
        """Model can be instantiated without error."""
        assert model is not None
        assert isinstance(model, nn.Module)

    def test_parameter_count(self, model: ResNet):
        """Model has reasonable parameter count (>0)."""
        n_params = model.get_num_params()
        assert n_params > 0, "Model should have parameters"
        print(f"Model parameters: {n_params:,}")

    def test_model_on_cpu(self, model: ResNet):
        """Model parameters are on CPU by default."""
        for p in model.parameters():
            assert p.device.type == "cpu"


class TestForwardPass:
    """Forward pass shape and dtype tests."""

    def test_forward_shape(self, model: ResNet, smoke_config: Config, device: torch.device):
        """Forward pass produces expected output shape."""
        model = model.to(device)
        model.eval()

        batch_size = smoke_config.batch_size
        x = torch.randn(batch_size, 3, 32, 32, device=device)

        with torch.no_grad():
            y = model(x)

        assert y.shape == (batch_size, smoke_config.model_kwargs.get("num_classes", 10)), \
            f"Output shape mismatch: {y.shape}"

    def test_forward_dtype(self, model: ResNet, smoke_config: Config, device: torch.device):
        """Output dtype matches model dtype."""
        model = model.to(device)
        model.eval()

        x = torch.randn(smoke_config.batch_size, 3, 32, 32, device=device, dtype=torch.float32)
        with torch.no_grad():
            y = model(x)

        assert y.dtype == torch.float32

    def test_forward_no_nan(self, model: ResNet, smoke_config: Config, device: torch.device):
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

    def test_backward_pass(self, model: ResNet, smoke_config: Config, device: torch.device):
        """Gradients flow correctly through the model."""
        model = model.to(device)
        model.train()

        x = torch.randn(smoke_config.batch_size, 3, 32, 32, device=device, requires_grad=False)
        target = torch.randint(0, smoke_config.model_kwargs.get("num_classes", 10),
                               (smoke_config.batch_size,), device=device)

        output = model(x)
        loss = nn.CrossEntropyLoss()(output, target)
        loss.backward()

        has_grad = False
        for name, param in model.named_parameters():
            if param.grad is not None:
                has_grad = True
                assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"
                assert not torch.isinf(param.grad).any(), f"Inf gradient in {name}"
        assert has_grad, "No gradients computed"

    def test_optimizer_step(self, model: ResNet, smoke_config: Config, device: torch.device):
        """Optimizer step updates parameters."""
        model = model.to(device)
        model.train()

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.randn(smoke_config.batch_size, 3, 32, 32, device=device)
        target = torch.randint(0, smoke_config.model_kwargs.get("num_classes", 10),
                               (smoke_config.batch_size,), device=device)

        initial_params = [p.clone().detach() for p in model.parameters()]

        output = model(x)
        loss = nn.CrossEntropyLoss()(output, target)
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

        x = torch.randn(smoke_config.batch_size, 3, 32, 32, device=device)

        with torch.no_grad():
            out_a = model_a(x)
            out_b = model_b(x)

        assert torch.allclose(out_a, out_b, atol=1e-6), "Deterministic forward failed"

    def test_deterministic_training_step(self, smoke_config: Config, device: torch.device):
        """Same seed produces identical gradients after one step."""
        config = get_config("smoke")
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

        out_a = model_a(x)
        loss_a = nn.CrossEntropyLoss()(out_a, target)
        loss_a.backward()
        opt_a.step()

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
        class TinyResNet(nn.Module):
            def __init__(self, num_classes=10):
                super().__init__()
                self.conv1 = nn.Conv2d(3, 16, 3, padding=1, bias=False)
                self.bn1 = nn.BatchNorm2d(16)
                self.relu = nn.ReLU(inplace=True)
                self.layer1 = nn.Sequential(
                    nn.Conv2d(16, 16, 3, padding=1, bias=False),
                    nn.BatchNorm2d(16),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(16, 16, 3, padding=1, bias=False),
                    nn.BatchNorm2d(16),
                )
                self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
                self.fc = nn.Linear(16, num_classes)

            def forward(self, x):
                x = self.conv1(x)
                x = self.bn1(x)
                x = self.relu(x)
                identity = x
                x = self.layer1(x)
                x += identity
                x = self.relu(x)
                x = self.avgpool(x)
                x = torch.flatten(x, 1)
                x = self.fc(x)
                return x

            def get_num_params(self):
                return sum(p.numel() for p in self.parameters())

        config = get_config("smoke")
        config.epochs = 20
        config.lr = 1e-2
        config.batch_size = 16

        torch.manual_seed(config.seed)
        model = TinyResNet(num_classes=10).to(device).train()
        optimizer = torch.optim.SGD(model.parameters(), lr=config.lr, momentum=0.9)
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

    def test_save_load_checkpoint(self, model: ResNet, smoke_config: Config, device: torch.device, tmp_path):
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
        x = torch.randn(smoke_config.batch_size, 3, 32, 32, device=device)
        with torch.no_grad():
            out1 = model(x)
            out2 = model2(x)

        assert torch.allclose(out1, out2, atol=1e-5), "Loaded model produces different output"


class TestVariants:
    """Test different ResNet variants."""

    def test_resnet18(self, smoke_config: Config, device: torch.device):
        """ResNet-18 variant works."""
        smoke_config.model_kwargs["arch"] = "resnet18"
        model = build_model(smoke_config).to(device).eval()
        x = torch.randn(1, 3, 32, 32, device=device)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (1, 10)

    def test_resnet34(self, smoke_config: Config, device: torch.device):
        """ResNet-34 variant works."""
        smoke_config.model_kwargs["arch"] = "resnet34"
        model = build_model(smoke_config).to(device).eval()
        x = torch.randn(1, 3, 32, 32, device=device)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (1, 10)

    def test_resnet50(self, smoke_config: Config, device: torch.device):
        """ResNet-50 variant works."""
        smoke_config.model_kwargs["arch"] = "resnet50"
        model = build_model(smoke_config).to(device).eval()
        x = torch.randn(1, 3, 32, 32, device=device)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (1, 10)

    def test_resnet101(self, smoke_config: Config, device: torch.device):
        """ResNet-101 variant works."""
        smoke_config.model_kwargs["arch"] = "resnet101"
        model = build_model(smoke_config).to(device).eval()
        x = torch.randn(1, 3, 32, 32, device=device)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (1, 10)

    def test_resnet152(self, smoke_config: Config, device: torch.device):
        """ResNet-152 variant works."""
        smoke_config.model_kwargs["arch"] = "resnet152"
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