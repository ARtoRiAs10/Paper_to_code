# TD3 — Twin Delayed DDPG

Fujimoto, van Hoof & Meger 2018, arXiv:1802.09477.

- `model.py`: `Actor`, twin `Critic`, `target_q` (min of twin targets),
  `smooth_target_action` (clipped policy noise), `critic_loss`, `soft_update`,
  `TD3Agent` (delayed actor updates every `policy_delay` steps)
- `test_model.py`: shapes/tanh bounds, min twin target, noise clipping,
  soft update, delayed actor update
- Run: `cd paper_implementations/10_reinforcement_learning/actor_critic/td3 && pytest test_model.py -v`
