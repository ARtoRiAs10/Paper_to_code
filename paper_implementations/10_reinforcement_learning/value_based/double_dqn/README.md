# Double DQN

van Hasselt, Guez & Silver 2015, arXiv:1509.06461.

- `model.py`: `QNetwork`, `double_dqn_target` (online argmax × target eval),
  `dqn_loss`, `DoubleDQNAgent`, `build_model`
- `test_model.py`: target formula, difference from vanilla DQN, gradients,
  agent step + target sync, action selection
- Run: `cd paper_implementations/10_reinforcement_learning/value_based/double_dqn && pytest test_model.py -v`
