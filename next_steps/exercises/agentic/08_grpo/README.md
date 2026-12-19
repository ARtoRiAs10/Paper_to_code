# Exercise 08 — GRPO (Group Relative Policy Optimisation)

**Paper:** DeepSeekMath (arXiv:2402.03300, §4.1) — see also
`paper_implementations/05_transformers_llm/deepseekmath/`

## Idea
Remove the value network (critic): for a prompt, sample a **group** of `G`
completions, score each with a verifiable reward `r_i`, and normalise within
the group:

```
A_i = (r_i - mean(r_1..r_G)) / (std(r_1..r_G) + eps)

surrogate = min(ratio*A, clip(ratio, 1-eps, 1+eps)*A),  ratio = pi_theta/pi_old
KL_k3     = pi_ref/pi_theta - log(pi_ref/pi_theta) - 1
loss      = -mean_i( mean_t(surrogate - beta*KL_k3) )
```

## Your task
Implement in `exercise.py`:
- `compute_group_advantages(rewards, group_size=None, unbiased=True, eps=1e-8)`
- `grpo_surrogate(logp, old_logp, advantages, clip_eps=0.2)`
- `grpo_loss(logp, old_logp, ref_logp, advantages, clip_eps=0.2,
  kl_coef=0.0, mask=None, return_stats=False)`
  - per-response normalisation: average over tokens then over responses
  - `return_stats` adds `loss`, `kl`, `ratio_mean`, `clip_fraction`

## Hints
- Group mean over last dim; std with `unbiased=True`; `+ eps` for stability.
- Clipping: `torch.minimum(ratio*A, clamp(ratio, 1-eps, 1+eps)*A)`.
- When `ref_logp == logp`, KL = 0; when policy differs, KL > 0.
- Masked (prompt) tokens must not contribute to the loss.

## Compare with the full implementation
`paper_implementations/05_transformers_llm/deepseekmath/deepseekmath.py`
includes the trainer, toy arithmetic reward and a tested end-to-end loop.

## Run
```bash
cd next_steps/exercises/agentic/08_grpo
pytest test_exercise.py -v
EXERCISE_IMPL=exercise pytest test_exercise.py -v
```
