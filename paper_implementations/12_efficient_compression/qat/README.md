# QAT — Quantization-Aware Training

Jacob et al. 2017, arXiv:1712.05877.

- `model.py`: `fake_quantize` (symmetric quantisation + straight-through
  estimator), `QATLinear`, `QATMLP`
- `test_model.py`: level count, error bound, STE gradient identity, layer
  shape/gradients, training reduces loss
- Run: `cd paper_implementations/12_efficient_compression/qat && pytest test_model.py -v`
