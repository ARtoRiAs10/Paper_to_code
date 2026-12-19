# DINO

Caron et al. 2021, arXiv:2104.14294.

- `model.py`: student/teacher encoders + heads, `dino_loss` (sharpened centered
  teacher vs student cross-entropy), `update_center`, EMA `update_teacher`
- `test_model.py`: loss formula, non-negativity, center update, stop-gradient
  teacher, EMA/center buffers, overfit pair
- Run: `cd paper_implementations/08_self_supervised/dino && pytest test_model.py -v`
