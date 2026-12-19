# Consistency Models

Song et al. 2023, arXiv:2303.01469.

- `model.py`: `ConsistencyNet` with skip/out boundary coefficients,
  `ConsistencyModel` with discretised consistency training loss (stop-gradient
  target), one-step and multistep sampling
- `test_model.py`: boundary parameterisation, loss decrease, sampling shapes,
  gradient path, deterministic one-step sampling
- Run: `cd paper_implementations/07_generative_models/consistency_models && pytest test_model.py -v`
