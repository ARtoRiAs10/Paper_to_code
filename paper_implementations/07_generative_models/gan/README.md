# GAN / DCGAN on MNIST

Goodfellow et al. 2014 (arXiv:1406.2661) + Radford et al. 2015 (arXiv:1511.06434).

- `on_mnist_dataset/GAN_tf.py`: PyTorch `Generator`, `Discriminator`
  (`weights_init`, guarded `train()` / `generate_samples()`)
- `test_model.py`: generator/discriminator shapes, gradients, weight init
- Run: `cd paper_implementations/07_generative_models/gan && pytest test_model.py -v`
