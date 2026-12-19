import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from Dropout import Dropout


def test_dropout_training_zeros_and_scales():
    np.random.seed(0)
    drop = Dropout(dropout_rate=0.5)
    X = np.ones((500, 20))
    out = drop.forward(X, training=True)
    zero_frac = (out == 0).mean()
    assert 0.4 < zero_frac < 0.6
    nz = out[out != 0]
    assert np.allclose(nz, 2.0)  # inverted dropout scaling 1/(1-p)


def test_dropout_eval_is_identity():
    drop = Dropout(dropout_rate=0.5)
    X = np.random.randn(10, 5)
    assert np.allclose(drop.forward(X, training=False), X)


def test_dropout_backward_uses_mask():
    np.random.seed(1)
    drop = Dropout(dropout_rate=0.5)
    X = np.ones((100, 10))
    drop.forward(X, training=True)
    dX = np.ones((100, 10))
    grad = drop.backward(dX)
    assert grad.shape == dX.shape
    assert np.allclose(grad, drop.mask)
