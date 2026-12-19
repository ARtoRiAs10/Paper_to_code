# Sprint A — Evaluation Harness

**Goal:** every paper reports a **task metric**, not just "forward pass works".

Currently the repo has:
- `benchmarks/results/summary.json` — params / latency / throughput (speed)
- `test_*.py` — shape / determinism / overfit unit tests (correctness)

Missing: a consistent **quality** metric per paper. This sprint adds it.

## 1. `scripts/evaluate_all.py` (target)

```
python scripts/evaluate_all.py --all --write-md docs/EVALUATION.md
python scripts/evaluate_all.py --paper 05_transformers_llm/deepseekmath
```

Writes:
- `benchmarks/results/eval_summary.json`
- `docs/EVALUATION.md`
- feeds `site/` evaluation tables

Per-family metrics:

| Family | Task | Metric |
|--------|------|--------|
| Classic ML | synthetic dataset | accuracy / F1 |
| CNN (ResNet/VGG/…/UNet) | tiny CIFAR / synthetic seg | accuracy / IoU |
| GRU / LSTM | copy / sequence task | token accuracy |
| Transformer | toy seq2seq | token accuracy, overfit gap |
| LLMs (LLaMA/Mistral/Mixtral/Mamba/DeepSeekMath) | tiny fixed corpus | perplexity, generation sanity |
| LoRA / QLoRA / DoRA / BitNet | adaptation / quantisation | trainable %, quant error, Δ vs base |
| FlashAttention-2 / Ring Attention | reference attention | max abs diff vs standard |
| Mixture-of-Depths | routing budget | active fraction == capacity |
| RL (DQN/PPO/REINFORCE) | CartPole / gridworld | return, success rate |
| DeepSeekMath GRPO | toy arithmetic | mean reward, pass@1 |
| Agentic (ReAct/ToT/Reflexion/RAG) | toy tools | success rate, steps, hit-rate, pass@k |

## 2. Per-paper `eval.py` contract

```python
def run_eval(config) -> dict:
    """Return {"task": str, "metrics": {...}, "baseline": float, "passed": bool}."""
```

Add to each `paper.yaml`:

```yaml
evaluation:
  task: "toy-arithmetic"
  metric: "accuracy"
  baseline: 0.25
  expected: ">= 0.90"
```

## 3. `docs/EVALUATION.md`

Generated report: one row per paper (task, metric, value, baseline, status),
grouped by field, with date / commit / device / seed.

## 4. `scripts/eval_agentic.py`

Runs the exercises in `next_steps/exercises/agentic/` and reports:
- CoT + self-consistency accuracy
- ReAct success rate and avg steps
- ToT nodes expanded / optimal path found
- Reflexion trial improvement (trial 1 vs final)
- Toolformer valid tool-call rate
- RAG retrieval hit-rate@k
- DPO preference accuracy / margin
- GRPO mean reward

## 5. Definition of Done

- [ ] `scripts/evaluate_all.py` runs on CPU in < 2 min
- [ ] every implemented paper has an entry in `eval_summary.json`
- [ ] `docs/EVALUATION.md` generated and linked from README + site
- [ ] site has an **Evaluation** page rendering the metrics table
- [ ] CI runs the evaluator nightly
