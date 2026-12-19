# AdaBoost

Freund & Schapire 1997, arXiv / JCSS: adaptive boosting of decision stumps.

- `ada_boost.py`: `AdaBoost(n_estimators)` (`fit` sample reweighting, `predict`
  weighted vote), guarded example under `__main__`
- `ada_boost2.py` / `ada_boost3.py`: scikit-learn / XGBoost reference snippets
- `test_model.py`: fits separable data after optional `sklearn` import
- Run: `cd paper_implementations/01_classic_ml/adaboost && pytest test_model.py -v`
