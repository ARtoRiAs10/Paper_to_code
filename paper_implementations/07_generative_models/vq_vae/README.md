# VQ-VAE

van den Oord, Vinyals & Kavukcuoglu 2017, arXiv:1711.00937.

- `model.py`: `VectorQuantizer` (nearest-neighbour codebook, straight-through
  estimator, codebook + commitment loss), `VQVAE`
- `test_model.py`: codebook indices, straight-through gradient, nearest
  neighbour, forward/loss, gradients
- Run: `cd paper_implementations/07_generative_models/vq_vae && pytest test_model.py -v`
