# WGAN-GP

Gulrajani et al. 2017, arXiv:1704.00028.

- `model.py`: `Generator`, `Critic`, `gradient_penalty`,
  `critic_loss`, `generator_loss`
- `test_model.py`: shapes, exact GP check for a linear critic, non-negativity,
  gradients through generator/critic
- Run: `cd paper_implementations/07_generative_models/wgan_gp && pytest test_model.py -v`
