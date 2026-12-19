# TRADES

Zhang et al. 2019, arXiv:1901.08573.

- `model.py`: `trades_loss` — CE on clean input + `β · KL(p(·|x) ‖ p(·|x_adv))`
  where `x_adv` maximises the KL under an `ℓ∞` budget; `build_model`
- `test_model.py`: β=0 reduces to CE, KL non-negative + β scaling, gradients,
  bounded perturbation
- Run: `cd paper_implementations/11_adversarial_robustness/trades && pytest test_model.py -v`
