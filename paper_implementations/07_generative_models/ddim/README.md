# DDIM — Denoising Diffusion Implicit Models

Song, Meng & Ermon 2020, arXiv:2010.02502.

- `model.py`: `MLPDenoiser`, `DDIM` with `q_sample`, noise-prediction loss and
  `ddim_sample(steps, eta)` (eta=0 deterministic; eta=1 stochastic)
- `test_model.py`: schedule, sample shape, determinism at eta=0, stochasticity
  at eta=1, sub-sampled steps, loss decrease
- Run: `cd paper_implementations/07_generative_models/ddim && pytest test_model.py -v`
