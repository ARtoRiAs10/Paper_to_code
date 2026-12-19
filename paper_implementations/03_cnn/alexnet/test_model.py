import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from AlexNet import AlexNet


def test_alexnet_forward_shape():
    m = AlexNet(num_classes=10)
    x = torch.randn(2, 3, 64, 64)
    out = m(x)
    assert out.shape == (2, 10)


def test_alexnet_has_expected_layers():
    m = AlexNet(num_classes=5)
    convs = [mod for mod in m.modules() if isinstance(mod, torch.nn.Conv2d)]
    assert len(convs) == 5
    assert isinstance(m.avgpool, torch.nn.AdaptiveAvgPool2d)


def test_alexnet_gradients_flow():
    m = AlexNet(num_classes=4)
    m(torch.randn(1, 3, 64, 64)).sum().backward()
    assert m.features[0].weight.grad is not None
    assert m.classifier[-1].weight.grad is not None
