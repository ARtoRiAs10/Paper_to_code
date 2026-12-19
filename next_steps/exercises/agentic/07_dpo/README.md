# Exercise 07 — Direct Preference Optimisation (DPO)

**Paper:** Rafailov et al. 2023, *Direct Preference Optimization: Your Language
Model is Secretly a Reward Model* (arXiv:2305.18290)

## Idea
Skip the reward model and RL loop: directly optimise the policy on preference
pairs `(chosen y_w, rejected y_l)` with the closed-form loss

```
L_DPO = -log sigmoid( beta * [ (log pi(y_w) - log pi_ref(y_w))
                             - (log pi(y_l) - log pi_ref(y_l)) ] )
```

## Your task
Implement in `exercise.py`:
- `dpo_loss(lc, lr, rc, rr, beta=0.1, return_stats=False)`
  - `lc/lr`: policy log-probs of chosen/rejected
  - `rc/rr`: reference-policy log-probs
  - returns mean loss; if `return_stats`, also
    `{'loss','chosen_reward','rejected_reward','reward_margin','preference_accuracy'}`
    where `reward = beta * (logp - ref_logp)`
- `toy_dpo_training(steps=50, beta=1.0, lr=0.1)`: optimise two scalar deltas
  added to `log(0.5)` with SGD; return `initial_margin`, `final_margin`,
  `loss`, `delta_chosen`, `delta_rejected`

## Hints
- `torch.nn.functional.logsigmoid` for numerical stability.
- When policy == reference, margin = 0 and loss = `ln 2`.
- After training the chosen delta should be larger than the rejected delta.

## Extend
Compare DPO with GRPO (exercise 08 / `05_transformers_llm/deepseekmath`):
DPO uses offline pairs; GRPO samples a group and uses relative rewards.

## Run
```bash
cd next_steps/exercises/agentic/07_dpo
pytest test_exercise.py -v
EXERCISE_IMPL=exercise pytest test_exercise.py -v
```
