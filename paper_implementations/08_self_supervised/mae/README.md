# MAE — Masked Autoencoders

He et al. 2021, arXiv:2111.06377.

- `model.py`: `patchify`/`unpatchify`, random patch masking, asymmetric
  encoder–decoder, mask tokens, MSE loss on masked patches only, `reconstruct`
- `test_model.py`: patch round-trip, mask counts, reconstruction shapes, overfit
  tiny batch, gradients
- Run: `cd paper_implementations/08_self_supervised/mae && pytest test_model.py -v`
