# No Free Lunch

Wolpert 1996: the lack of a priori distinctions between learning algorithms.

- `data/generate_data.py`: pure-NumPy `generate_dataset1` (linearly separable)
  and `generate_dataset2` (XOR-like); CSV export guarded under `__main__`
- `algorithms/decision_tree.py`, `algorithms/knn.py`: scikit-learn wrappers
  (optional `sklearn`)
- `main.py`: demo comparing algorithms across datasets
- `test_model.py`: dataset shapes/separation, algorithm train/evaluate
- Run: `cd paper_implementations/17_theory_analysis/no_free_lunch && pytest test_model.py -v`
