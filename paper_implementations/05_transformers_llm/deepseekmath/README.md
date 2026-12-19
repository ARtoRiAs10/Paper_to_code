# DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models

Implementation of **DeepSeekMath** (arXiv:2402.03300) — the paper that introduced
**GRPO (Group Relative Policy Optimization)**.

> Selected as the most-cited paper (12,171 citations) for 2024–2025 on the
> [ML-Quant ML papers](https://www.ml-quant.com/papers/ml/) tracker.

## Key contributions

1. **DeepSeekMath-Base 7B** — math-specialised pretraining corpus (120B math tokens)
   with a 7B model reaching 51.7% on the MATH benchmark.
2. **GRPO** — a critic-free reinforcement learning algorithm for RL with
   verifiable rewards (RLVR). Instead of training a value network (critic) like
   PPO, GRPO uses the **group of sampled completions for the same prompt** as
   the baseline for advantage estimation.

## GRPO algorithm

For each prompt $q$, sample a group of $G$ completions $\{o_1,\dots,o_G\}$ from
the old policy and receive scalar rewards $r_i$:

```
A_i = (r_i - mean(r_1..r_G)) / std(r_1..r_G)              # group-relative advantage

ratio_{i,t} = pi_theta(o_{i,t} | q, o_{i,<t}) / pi_old(...)
surrogate   = min(ratio * A_i, clip(ratio, 1-eps, 1+eps) * A_i)
KL_k3       = pi_ref/pi_theta - log(pi_ref/pi_theta) - 1  # unbiased, >= 0

J_GRPO = E[ 1/G sum_i 1/|o_i| sum_t (surrogate - beta * KL_k3) ]
```

The critic is eliminated, halving memory versus PPO and enabling large-scale
RL post-training (this became the backbone of DeepSeek-R1).

## Implementation (`deepseekmath.py`)

| Component | Description |
|---|---|
| `GRPOConfig` | group_size, clip_eps, kl_coef, lr, loss_type |
| `compute_group_advantages` | per-group mean/std normalisation |
| `grpo_loss` | clipped surrogate + k3 KL, prompt masking, per-response normalisation |
| `TinyCausalLM` | small causal transformer for toy experiments |
| `ToyArithmeticReward` | verifiable-reward toy environment |
| `GRPOTrainer` | sampling loop, group advantage, policy update |

## Quick start

```python
import torch
from deepseekmath import (
    GRPOConfig, GRPOTrainer, TinyCausalLM, ToyArithmeticReward, compute_group_advantages
)

# Group-relative advantages
rewards = torch.tensor([[1.0, 0.0, 0.0, 1.0], [2.0, 1.0, 0.0, 1.0]])
adv = compute_group_advantages(rewards)   # group mean 0, std 1

# Toy GRPO training
policy = TinyCausalLM(vocab_size=8, d_model=32, n_layers=1, n_heads=2, max_seq_len=8)
trainer = GRPOTrainer(
    policy,
    reward_fn=ToyArithmeticReward(vocab_size=8),
    config=GRPOConfig(group_size=4, lr=3e-3, kl_coef=0.0),
    prompt_len=1, completion_len=2, vocab_size=8,
)
prompts = torch.tensor([[3], [5]])
for _ in range(40):
    stats = trainer.step(prompts)
print(stats.reward_mean)   # improves from ~0.06 -> ~1.0
```

## Tests

```bash
pytest test_deepseekmath.py -v    # 28 tests
```

Covers: group-relative normalisation (zero-mean/unit-std/group independence),
loss formula against manual calculation, clipping, KL estimator, masking,
causality of `TinyCausalLM`, reward range, trainer reward improvement, frozen
reference policy, and gradient flow.

## Citation

```bibtex
@article{shao2024deepseekmath,
  title={DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models},
  author={Shao, Zhihong and Wang, Peiyi and Zhu, Qihao and Xu, Runxin and Song, Junxiao and Bi, Xiao and others},
  journal={arXiv preprint arXiv:2402.03300},
  year={2024}
}
```