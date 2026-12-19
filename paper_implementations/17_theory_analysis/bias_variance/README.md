# Bias–Variance Trade-off

Geman, Bienenstock & Doursat 1992; Hastie, Tibshirani & Friedman: bias–variance decomposition.

- `neural_network/neural_network.py`: NumPy `NeuralNetwork` (sigmoid MLP,
  L2-regularised backward pass, train/predict)
- `neural_network/regularization.py`: `l2_regularization(_derivative)`
- `neural_network/utils.py`: `train_test_split`, `accuracy`
- `nn_Scikit_learn.py`, `nn_tf.py`: reference implementations
- `test_model.py`: forward shapes, training loss decrease, regularisation, utils
- Run: `cd paper_implementations/17_theory_analysis/bias_variance && pytest test_model.py -v`
