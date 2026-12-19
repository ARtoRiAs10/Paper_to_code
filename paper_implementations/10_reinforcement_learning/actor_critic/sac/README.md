# SAC — Soft Actor-Critic

Haarnoja et al. 2018, arXiv:1801.01290.

- `model.py`: `GaussianPolicy` (reparameterised sample + log-prob), `TwinQ`,
  `soft_q_loss`, `soft_value_target`, `actor_loss` (`α log π − Q`), `soft_update`,
  `SACAgent.update`
- `test_model.py`: sample shapes/log-prob, twin-Q min, actor loss/entropy,
  soft target, soft update, full update step
- Run: `cd paper_implementations/10_reinforcement_learning/actor_critic/sac && pytest test_model.py -v`
