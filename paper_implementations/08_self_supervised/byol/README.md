# BYOL — Bootstrap Your Own Latent

Grill et al. 2020, arXiv:2006.07733.

- `model.py`: online encoder/projector/predictor + EMA target encoder/projector,
  `byol_loss` (symmetric negative cosine similarity), `ema_update`, `BYOL`
- `test_model.py`: zero loss for identical, loss range, EMA direction, target
  stop-gradient, overfit pair, encoder shape
- Run: `cd paper_implementations/08_self_supervised/byol && pytest test_model.py -v`
