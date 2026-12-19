# Batch Normalization

Ioffe & Szegedy 2015: normalizing layer inputs by mini-batch statistics.

- `BN_From_scratch.py`: `BatchNorm` (batch mean/var, running stats, affine
  gamma/beta) in NumPy
- `BatchNorm.py`, `BatchNorm2.py`: PyTorch variants (`ModelWithBN`)
- `test_model.py`: batch normalization statistics, running stats / eval mode,
  learnable affine parameters
- Run: `cd paper_implementations/02_deep_learning_foundations/batchnorm && pytest test_model.py -v`
