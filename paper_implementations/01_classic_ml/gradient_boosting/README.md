# Gradient Boosting Machine

Friedman 2001: greedy function approximation — gradient boosting.

- `GBM.py`: `RegressionStump` (depth-1 regression tree), `GradientBoostingRegressor`
  (pseudo-residual fitting, shrinkage), sklearn only used in guarded `__main__`
- `test_model.py`: stump step fit, MSE reduction on linear target
- Run: `cd paper_implementations/01_classic_ml/gradient_boosting && pytest test_model.py -v`
