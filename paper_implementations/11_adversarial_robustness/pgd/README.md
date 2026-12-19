# PGD — Projected Gradient Descent / Adversarial Training

Madry et al. 2018, arXiv:1706.06083.

- `model.py`: `SmallCNN`, `pgd_attack` (iterative L∞ ascent + projection),
  `adversarial_train_step`, `robust_accuracy`
- `test_model.py`: L∞ budget, PGD ≥ 1-step FGSM, determinism, training update, robust accuracy
- Run: `cd paper_implementations/11_adversarial_robustness/pgd && pytest test_model.py -v`
