# Double Descent

Belkin et al. 2019 (arXiv:1812.11118) / Nakkiran et al. 2020 (arXiv:1912.02292).

- `model.py`: polynomial features, synthetic regression, ridge fit, and
  `double_descent_curve` sweeping model complexity through the interpolation
  threshold; `peak_and_overfit_regime` reports peak vs overparameterised error
- `test_model.py`: feature shapes, curve structure, peak/recovery, determinism
- Run: `cd paper_implementations/17_theory_analysis/double_descent && pytest test_model.py -v`
