# PatchTST

Nie et al. 2023, arXiv:2211.14730.

- `model.py`: `PatchTST` — channel-independent patching (`unfold`), linear patch
  embedding + positional embedding, transformer encoder, flatten + linear head
  to forecast horizon; `build_model`
- `test_model.py`: patch count/shape, multivariate, channel independence,
  overfit tiny series, gradients
- Run: `cd paper_implementations/15_time_series/patchtst && pytest test_model.py -v`
