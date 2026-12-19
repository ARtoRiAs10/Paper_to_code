import importlib.util
import sys
from pathlib import Path
import torch

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("gan_model", HERE / "on_mnist_dataset" / "GAN_tf.py")
gan = importlib.util.module_from_spec(spec)
sys.modules["gan_model"] = gan
spec.loader.exec_module(gan)


def test_generator_and_discriminator_shapes():
    g = gan.Generator(latent_dim=16, ngf=8, channels=1)
    d = gan.Discriminator(channels=1, ndf=8)
    z = torch.randn(2, 16, 1, 1)
    img = g(z)
    assert img.shape == (2, 1, 28, 28)
    assert img.min() >= -1.0 and img.max() <= 1.0
    out = d(img)
    assert out.shape == (2, 1)
    assert (out >= 0).all() and (out <= 1).all()


def test_gan_gradients_flow():
    g = gan.Generator(latent_dim=8, ngf=8, channels=1)
    d = gan.Discriminator(channels=1, ndf=8)
    img = g(torch.randn(2, 8, 1, 1))
    d(img).mean().backward()
    assert g.main_28[0].weight.grad is not None
    assert d.main[0].weight.grad is not None


def test_weights_init_runs():
    g = gan.Generator(latent_dim=8, ngf=8, channels=1)
    g.apply(gan.weights_init)
    assert torch.isfinite(g.main_28[0].weight).all()
