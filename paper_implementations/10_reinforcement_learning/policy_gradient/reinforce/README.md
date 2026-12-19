# REINFORCE

Williams 1992: simple statistical gradient-following algorithms for connectionist RL.

- `REINFORCE.py`: `PolicyNetwork`, `calculate_discounted_rewards`,
  `generate_episode`, `train()` (gym/gymnasium imported lazily)
- `test_model.py`: policy probabilities, discounted return formula, gradients
- Run: `cd paper_implementations/10_reinforcement_learning/policy_gradient/reinforce && pytest test_model.py -v`
