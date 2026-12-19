# Agentic Lab — Exercises

Practice the algorithms behind modern agentic/alignment LLMs with deterministic
mock tools and toy environments. **CPU only, no API keys.**

| # | Folder | Paper | Core skill |
|---|--------|-------|------------|
| 01 | [`01_cot_self_consistency`](01_cot_self_consistency/) | CoT (2201.11903) + Self-Consistency (2203.11171) | prompt, parse answers, majority vote |
| 02 | [`02_react`](02_react/) | ReAct (2210.03629) | Thought → Action → Observation loop |
| 03 | [`03_tree_of_thoughts`](03_tree_of_thoughts/) | ToT (2305.10601) | beam search over thought states |
| 04 | [`04_reflexion`](04_reflexion/) | Reflexion (2303.11366) | verbal memory across trials |
| 05 | [`05_toolformer`](05_toolformer/) | Toolformer (2302.04761) | self-supervised tool annotation |
| 06 | [`06_rag`](06_rag/) | RAG (2005.11401) | TF-IDF retrieval + extractive reader |
| 07 | [`07_dpo`](07_dpo/) | DPO (2305.18290) | closed-form preference loss |
| 08 | [`08_grpo`](08_grpo/) | DeepSeekMath / GRPO (2402.03300) | group-relative advantage + clipping |

## How each folder works

```
<exercise>/
├── README.md         # idea, task, hints, run commands
├── exercise.py       # YOUR code to implement (raises NotImplementedError)
├── solution.py       # reference implementation
└── test_exercise.py  # tests; default targets solution.py
```

## Run

```bash
cd next_steps/exercises/agentic

# all reference solutions
python run_all.py

# test one exercise (reference)
cd 02_react && pytest test_exercise.py -v

# test your own implementation
cd 02_react && EXERCISE_IMPL=exercise pytest test_exercise.py -v

# check which of your exercise.py files are done
python run_all.py --check-student
```

## Shared mock infrastructure

`mock_llm.py` provides:
- `safe_eval` / `CalculatorTool` — AST-safe arithmetic (`calculator[2 + 2]`)
- `SearchTool` — tiny dictionary-backed web search
- `MockLLM` — deterministic noisy mock LLM (`generate`, `solve_math`)
- `MockReActLLM`, `MockReflexiveLLM`, `MockToolformerLLM` — scripted agents

**Interactive versions** of these ideas (CoT voting, ReAct, ToT, GRPO, DPO)
are available on the website at `site/exercises.html`.
