# N-BEATS

Oreshkin et al. 2019, arXiv:1905.10437.

- `model.py`: `trend_basis`, `NBeatsBlock` (MLP → backcast/forecast basis
  coefficients → basis expansion), `NBeats` (residual backcast subtraction +
  forecast accumulation)
- `test_model.py`: trend basis, block shapes, residual stacking identity, overfit
  tiny series, trend variant + gradients
- Run: `cd paper_implementations/15_time_series/nbeats && pytest test_model.py -v`
