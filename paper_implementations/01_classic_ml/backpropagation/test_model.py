import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from implementation import (sigmoid, sigmoid_derivative, mse_loss,
                            mse_derivative, Layer, NeuralNetwork)


def test_activations_and_losses():
    x = np.array([0.0, 2.0])
    s = sigmoid(x)
    assert np.allclose(s, [0.5, 1 / (1 + np.exp(-2))])
    assert np.allclose(sigmoid_derivative(s), s * (1 - s))
    y_true = np.array([1.0, 1.0]); y_pred = np.array([0.0, 0.0])
    assert abs(mse_loss(y_true, y_pred) - 1.0) < 1e-9
    d = mse_derivative(y_true, y_pred)
    assert d.shape == y_true.shape and (d < 0).all()


def test_layer_forward_backward_shapes():
    np.random.seed(0)
    layer = Layer(3, 4, sigmoid, sigmoid_derivative)
    x = np.random.randn(5, 3)
    out = layer.forward(x)
    assert out.shape == (5, 4)
    grad_in = layer.backward(np.ones_like(out), learning_rate=0.01)
    assert grad_in.shape == (5, 3)


def test_xor_training_reduces_loss():
    np.random.seed(0)
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[0], [1], [1], [0]], dtype=float)
    nn = NeuralNetwork([
        Layer(2, 8, sigmoid, sigmoid_derivative),
        Layer(8, 1, sigmoid, sigmoid_derivative),
    ])
    before = mse_loss(y, nn.forward(X))
    nn.train(X, y, learning_rate=1.0, epochs=3000)
    after = mse_loss(y, nn.forward(X))
    assert after < before * 0.25
    acc = ((nn.forward(X) > 0.5).astype(float) == y).mean()
    assert acc == 1.0
