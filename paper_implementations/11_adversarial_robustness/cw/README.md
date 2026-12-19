# C&W L2 Attack

Carlini & Wagner 2016, arXiv:1608.04644.

- `model.py`: `cw_margin` (`max_{j≠y} Z_j − Z_y + κ`), `cw_l2_objective`
  (`‖δ‖² + c·f(x+δ)`), `cw_l2_attack` (Adam optimisation over δ)
- `test_model.py`: margin formula, objective formula, attack shape/finiteness,
  margin reduction on a linear model, non-zero perturbation
- Run: `cd paper_implementations/11_adversarial_robustness/cw && pytest test_model.py -v`
