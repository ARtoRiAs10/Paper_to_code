# DeiT — Data-efficient Image Transformers

Touvron et al. 2020, arXiv:2012.12877.

- `model.py`: `DeiT` with a class token + a **distillation token**, separate
  heads, `deit_loss` (hard-label + optional soft teacher distillation)
- `test_model.py`: forward shapes, distinct tokens, loss formulas, gradients
- Run: `cd paper_implementations/06_vision_transformers/deit && pytest test_model.py -v`
