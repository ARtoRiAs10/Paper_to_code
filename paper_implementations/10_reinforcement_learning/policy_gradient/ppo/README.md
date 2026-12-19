# PPO — Proximal Policy Optimization

Schulman et al. 2017, arXiv:1707.06347.

- `PPO.py`: `PPOConfig`, `Actor` (categorical policy), `Critic` (value net),
  `PPO` (GAE advantages, clipped surrogate objective with entropy bonus, K-epoch
  minibatch updates), `Memory`, `train()` on CartPole
- `test_model.py`: policy/critic shapes, action sampling, GAE advantages,
  clipped objective, update step improves preferred action
- Run: `cd paper_implementations/10_reinforcement_learning/policy_gradient/ppo && pytest test_model.py -v`
