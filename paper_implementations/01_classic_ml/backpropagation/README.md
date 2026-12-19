# Backpropagation

Rumelhart, Hinton & Williams 1986: learning representations by back-propagating errors.

- `implementation.py`: `sigmoid`, `mse_loss`, `Layer`, `NeuralNetwork` (forward,
  backward, train), XOR demo under `__main__`
- `test_model.py`: activations/loss, layer shapes, XOR convergence
- Run: `cd paper_implementations/01_classic_ml/backpropagation && pytest test_model.py -v`
