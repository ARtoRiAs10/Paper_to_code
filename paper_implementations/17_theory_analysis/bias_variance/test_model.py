import sys
from pathlib import Path
import numpy as np

NN_DIR = Path(__file__).parent / "neural_network"
sys.path.insert(0, str(NN_DIR))
from neural_network import NeuralNetwork
from regularization import l2_regularization, l2_regularization_derivative
from utils import train_test_split, accuracy


def test_network_forward_range_and_shape():
    np.random.seed(0)
    net = NeuralNetwork(input_size=2, hidden_size=6, output_size=1)
    X = np.random.randn(5, 2)
    out = net.forward(X)
    assert out.shape == (5, 1)
    assert (out >= 0).all() and (out <= 1).all()


def test_network_learns_and_function():
    np.random.seed(0)
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[0], [1], [1], [1]], dtype=float)  # OR
    net = NeuralNetwork(2, 6, 1, reg_lambda=0.0)
    before = np.mean((net.forward(X) - y) ** 2)
    net.train(X, y, epochs=4000, learning_rate=1.0)
    after = np.mean((net.forward(X) - y) ** 2)
    assert after < before * 0.5
    pred = (net.predict(X) > 0.5).astype(float)
    assert (pred == y).mean() >= 0.75


def test_regularization_formula():
    w = np.array([[1.0, -2.0], [0.5, 0.0]])
    assert np.isclose(l2_regularization(w, 0.1), 0.5 * 0.1 * np.sum(w ** 2))
    assert np.allclose(l2_regularization_derivative(w, 0.1), 0.1 * w)


def test_utils_split_and_accuracy():
    X = np.arange(20).reshape(10, 2)
    y = np.arange(10)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
    assert Xtr.shape[0] == 8 and Xte.shape[0] == 2
    assert accuracy(np.array([1, 2, 3]), np.array([1, 0, 3])) == 2 / 3
