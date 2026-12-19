# Prioritized Experience Replay

Schaul et al. 2015, arXiv:1511.05952.

- `model.py`: `SumTree` (prefix-sum tree), `PrioritizedReplayBuffer`
  (proportional priorities `|δ|^α`, importance-sampling weights `(N·P)^{-β}`)
- `test_model.py`: sum tree totals/updates, buffer capacity/overwrite, priority
  sampling bias, IS weight bounds, priority updates
- Run: `cd paper_implementations/10_reinforcement_learning/value_based/prioritized_replay && pytest test_model.py -v`
