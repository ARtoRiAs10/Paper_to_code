# Randomized Smoothing

Cohen, Rosenfeld & Kolter 2019, arXiv:1902.02918.

- `model.py`: `smooth_predict` (Gaussian noise majority vote),
  `certified_radius` (`σ·Φ⁻¹(p_A)` if `p_A > 0.5` else 0),
  `robust_radius_from_counts` (binomial lower confidence bound), `certify`
- `test_model.py`: radius formula, monotonicity, conservative LCB, constant
  classifier smoothing, seed determinism, certify output
- Run: `cd paper_implementations/11_adversarial_robustness/randomized_smoothing && pytest test_model.py -v`
