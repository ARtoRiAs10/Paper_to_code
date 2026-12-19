# Decision Transformer

Chen et al. 2021, arXiv:2106.01345.

- `model.py`: `DecisionTransformer` — embeddings for state, action,
  return-to-go and timestep, causal transformer encoder, action/state heads,
  `get_action` (greedy)
- `test_model.py`: shapes, causality, return-conditioning effect, overfit
  toy trajectory, greedy action + gradients
- Run: `cd paper_implementations/10_reinforcement_learning/offline_rl/decision_transformer && pytest test_model.py -v`
