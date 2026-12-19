# Scaling Laws

Kaplan et al. 2020 (arXiv:2001.08361) and Hoffmann et al. 2022 (Chinchilla,
arXiv:2203.15556).

- `model.py`: `power_law_loss`, `fit_power_law` (log-linear regression),
  `compute_optimal_allocation` (minimise `a_n N^-αn + a_d D^-αd` s.t. `C = 6ND`)
- `test_model.py`: monotonicity, exponent recovery, allocation constraint,
  scaling behaviour, tokens-per-parameter range
- Run: `cd paper_implementations/17_theory_analysis/scaling_laws && pytest test_model.py -v`
