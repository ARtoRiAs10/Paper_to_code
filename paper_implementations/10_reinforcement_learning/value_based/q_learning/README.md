# Q-Learning

Watkins & Dayan 1992: Q-learning (tabular temporal-difference control).

- `q_learning.py`: `QLearning` (epsilon-greedy action selection, TD update, train loop)
- `environment.py`: `GridWorld` toy environment
- `main.py`, `DQN.py`: demo script / DQN variant in same folder (optional `gymnasium`)
- `test_model.py`: GridWorld dynamics, TD update formula, greedy action selection
- Run: `cd paper_implementations/10_reinforcement_learning/value_based/q_learning && pytest test_model.py -v`
