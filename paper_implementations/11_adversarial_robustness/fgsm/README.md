# FGSM — Fast Gradient Sign Method

Goodfellow, Shlens & Szegedy 2014, arXiv:1412.6572.

- `model.py`: `SmallCNN`, `fgsm_attack` (`x + eps·sign(∇_x CE)`),
  `adversarial_training_step`, `accuracy`
- `test_model.py`: L∞ budget, exact gradient-sign formula, loss increase,
  adversarial training update, accuracy
- Run: `cd paper_implementations/11_adversarial_robustness/fgsm && pytest test_model.py -v`
