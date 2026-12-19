# Dueling DQN

Wang et al. 2016, arXiv:1511.06581.

- `model.py`: `DuelingQNetwork` with value and advantage streams,
  `Q = V + A - mean(A)`, `decompose()`
- `test_model.py`: shape, decomposition identity, centred advantage, gradients, toy overfit
- Run: `cd paper_implementations/10_reinforcement_learning/value_based/dueling_dqn && pytest test_model.py -v`
