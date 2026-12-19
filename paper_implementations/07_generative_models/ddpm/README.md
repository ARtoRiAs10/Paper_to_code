# DDPM — Denoising Diffusion Probabilistic Models

Ho, Jain & Abbeel 2020, arXiv:2006.11239.

- `model.py`: linear beta schedule, `MLPDenoiser`, `DDPM` with closed-form
  `q_sample`, noise-prediction loss, ancestral `p_sample` / `sample`
- `test_model.py`: schedule, timestep embedding, q_sample formula, loss
  decrease, sampling shape, gradients
- Run: `cd paper_implementations/07_generative_models/ddpm && pytest test_model.py -v`
