import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from BN_From_scratch import BatchNorm


def test_batchnorm_training_normalizes_batch():
    np.random.seed(0)
    bn = BatchNorm(4)
    x = np.random.randn(32, 4) * 3.0 + 5.0
    y = bn.forward(x, training=True)
    assert y.shape == x.shape
    assert np.allclose(y.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(y.var(axis=0), 1.0, atol=1e-4)


def test_batchnorm_updates_running_stats_and_eval():
    np.random.seed(0)
    bn = BatchNorm(4)
    x = np.random.randn(16, 4) * 2.0 + 1.0
    bn.forward(x, training=True)
    assert np.abs(bn.running_mean).sum() > 0
    assert not np.allclose(bn.running_var, np.ones(4))
    y_eval = bn.forward(x, training=False)
    assert y_eval.shape == x.shape
    assert np.isfinite(y_eval).all()


def test_batchnorm_learnable_affine():
    bn = BatchNorm(3)
    bn.gamma = np.array([2.0, 2.0, 2.0])
    bn.beta = np.array([1.0, 1.0, 1.0])
    x = np.random.randn(10, 3)
    y = bn.forward(x, training=True)
    assert np.allclose(y.mean(axis=0), 1.0, atol=1e-5)
