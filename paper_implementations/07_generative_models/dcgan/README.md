# DCGAN

Radford, Metz & Chintala 2015, arXiv:1511.06434.

- `model.py`: `Generator` (transposed conv stack, BatchNorm, ReLU, Tanh),
  `Discriminator` (strided conv, LeakyReLU, BatchNorm), DCGAN weight init
- `test_model.py`: shapes/range, latent input, gradients, latent interpolation
- Run: `cd paper_implementations/07_generative_models/dcgan && pytest test_model.py -v`
