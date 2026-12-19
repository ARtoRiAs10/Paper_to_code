# DQN — Deep Q-Network

Mnih et al. 2015: human-level control through deep reinforcement learning.

- `DQN.py`: `DQN` (CNN Q-network), `ReplayBuffer` (deque experience replay),
  `DQNAgent` (epsilon-greedy, target network, Huber loss); gym imported lazily
- `wrappers.py`: Atari preprocessing wrappers (optional `gym`)
- `test_model.py`: Q-network shapes/gradients, replay buffer push/sample
- Run: `cd paper_implementations/10_reinforcement_learning/value_based/dqn && pytest test_model.py -v`
