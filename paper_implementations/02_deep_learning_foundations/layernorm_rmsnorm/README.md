# LayerNorm / RMSNorm

From-scratch implementations of Layer Normalization (Ba, Kiros & Hinton 2016,
arXiv:1607.06450) and RMSNorm (Zhang & Sennrich 2019, arXiv:1910.07467).

- `model.py`: `LayerNorm`, `RMSNorm`, `NormBlock`, `build_model`
- `test_model.py`: statistics, numerical match to `nn.LayerNorm`, RMS formula, gradients
- Run: `cd paper_implementations/02_deep_learning_foundations/layernorm_rmsnorm && pytest test_model.py -v`
