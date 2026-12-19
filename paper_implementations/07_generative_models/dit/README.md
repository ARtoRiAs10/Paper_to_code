# DiT — Diffusion Transformer

Peebles & Xie 2022, arXiv:2212.09748.

- `model.py`: patchify conv, sinusoidal timestep embedding, `DiTBlock` with
  adaLN-Zero conditioning, `DiT` noise predictor with unpatchify head
- `test_model.py`: shapes, timestep conditioning, identity-at-init property,
  overfit tiny batch, gradients
- Run: `cd paper_implementations/07_generative_models/dit && pytest test_model.py -v`
