# Next Steps — Roadmap, Evaluation & Agentic Exercises

This folder holds the **forward plan** for Paper to Code: what to build next,
how to evaluate it, and hands-on **agentic LLM exercises** to practise and
understand the algorithms.

It is mirrored on the website:
- `site/roadmap.html` — this roadmap, rendered
- `site/exercises.html` — agentic learning path + interactive 3D/JS labs

---

## Contents

| Path | What it is |
|------|-----------|
| [`01_evaluation_plan.md`](01_evaluation_plan.md) | Unified evaluation harness design (task metrics per paper) |
| [`02_agentic_llm_plan.md`](02_agentic_llm_plan.md) | Agentic LLM + alignment paper roadmap (ReAct, Reflexion, ToT, Toolformer, RAG, DPO, KTO, RLHF) |
| [`03_vision_multimodal_plan.md`](03_vision_multimodal_plan.md) | Vision / multimodal / generative / GNN / adversarial next papers |
| [`04_engineering_plan.md`](04_engineering_plan.md) | CI, coverage, reproducibility, website upgrades |
| [`05_exercises_agentic.md`](05_exercises_agentic.md) | Agentic exercises learning guide + rubric |
| [`exercises/agentic/`](exercises/agentic/) | Runnable exercises (starter + reference solution + tests) |
| [`evaluation/eval_harness.py`](evaluation/eval_harness.py) | Starter task-evaluation harness (metrics → JSON/Markdown) |
| [`art/`](art/) | Roadmap / agent-loop artwork (also copied to the site) |

## Quick start

```bash
# Run the agentic exercise reference solutions
python next_steps/exercises/agentic/run_all.py

# Run the exercise test suite
cd next_steps/exercises/agentic && python -m pytest -q

# Check your own implementations against the reference
python next_steps/exercises/agentic/run_all.py --check-student

# Run the starter evaluation harness
python next_steps/evaluation/eval_harness.py

# Rebuild the website (includes Roadmap + Agentic Lab pages)
python scripts/build_site.py
```

## Learning path (agentic)

1. **Chain-of-Thought + Self-Consistency** → `01_cot_self_consistency/`
2. **ReAct** (reason + act + observe) → `02_react/`
3. **Tree-of-Thoughts** (search over thoughts) → `03_tree_of_thoughts/`
4. **Reflexion** (verbal self-reflection across trials) → `04_reflexion/`
5. **Toolformer** (self-supervised tool annotation) → `05_toolformer/`
6. **RAG** (retrieval-augmented generation) → `06_rag/`
7. **DPO** (direct preference optimisation) → `07_dpo/`
8. **GRPO** (group relative policy optimisation) → `08_grpo/`

Every exercise ships with `README.md`, a TODO `exercise.py`, a reference
`solution.py`, and `test_exercise.py` (tests for the reference solution).
No API keys or GPUs are needed — everything uses a deterministic mock LLM and
toy environments.
