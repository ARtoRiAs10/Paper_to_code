# VAE — Auto-Encoding Variational Bayes

Kingma & Welling 2013, arXiv:1312.6114.

- `model.py`: `VAE` (encoder → μ/log σ² → reparameterise → decoder), ELBO loss
  (BCE + β·KL), `sample`, `reconstruct`, `build_model`
- `test_model.py`: shapes, KL ≥ 0, reparam gradients, sampling, overfit batch
- Run: `cd paper_implementations/07_generative_models/vae && pytest test_model.py -v`
