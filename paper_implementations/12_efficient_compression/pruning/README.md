# Pruning / Lottery Ticket

Frankle & Carbin 2018, arXiv:1803.03635.

- `model.py`: `compute_magnitude_mask`, `prune_linear_`, `global_magnitude_prune_`,
  `iterative_prune_`, `masked_forward_fix_`
- `test_model.py`: exact mask sparsity, zeroed weights + masks, global sparsity,
  forward + mask repair, iterative pruning
- Run: `cd paper_implementations/12_efficient_compression/pruning && pytest test_model.py -v`
