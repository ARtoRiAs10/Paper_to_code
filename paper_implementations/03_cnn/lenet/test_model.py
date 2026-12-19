import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from LeNet2 import LeNet5 as LeNetTorch
from LeNet import LeNet5 as LeNetNumpy


def test_lenet_torch_forward_on_mnist_shape():
    m = LeNetTorch()
    out = m(torch.randn(2, 1, 28, 28))
    assert out.shape == (2, 10)


def test_lenet_torch_gradients():
    m = LeNetTorch()
    m(torch.randn(1, 1, 28, 28)).sum().backward()
    assert m.conv1.weight.grad is not None
    assert m.fc3.weight.grad is not None


def test_lenet_numpy_parameter_shapes():
    m = LeNetNumpy()
    assert m.conv1.shape == (6, 1, 5, 5)
    assert m.conv2.shape == (16, 6, 5, 5)
    assert m.fc3.shape == (10, 84)
