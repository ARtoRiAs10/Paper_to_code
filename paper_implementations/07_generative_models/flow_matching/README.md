# Flow Matching

Lipman et al. 2022, arXiv:2210.02747.

- `model.py`: `VelocityMLP`, `FlowMatching` with linear interpolant
  `x_t = (1-t)x_0 + t x_1`, target velocity `x_1 - x_0`, MSE regression, and
  Euler ODE sampling
- `test_model.py`: interpolant closed form, loss decrease, deterministic
  sampling, velocity field learns mean flow, gradients
- Run: `cd paper_implementations/07_generative_models/flow_matching && pytest test_model.py -v`
