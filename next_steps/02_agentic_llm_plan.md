# Sprint B — Agentic LLM & Alignment Roadmap

Target folder: `paper_implementations/10_reinforcement_learning/agentic_llm/`
(and alignment papers in `05_transformers_llm/` or `agentic_llm/`).

Design rule: **CPU-runnable with mock tools/deterministic toy environments**;
no API keys required. Optional LLM backend adapter for real models.

## Agentic papers

| Paper | arXiv | Folder | Core idea | Eval |
|-------|-------|--------|-----------|------|
| Chain-of-Thought + Self-Consistency | 2201.11903, 2203.11171 | `agentic_llm/cot_self_consistency` | sample reasoning chains, majority vote | exact-match accuracy |
| ReAct | 2210.03629 | `agentic_llm/react` | interleave Thought / Action / Observation | success rate, steps |
| Tree-of-Thoughts | 2305.10601 | `agentic_llm/tree_of_thoughts` | search over thought states (BFS/DFS) | path found, nodes expanded |
| Reflexion | 2303.11366 | `agentic_llm/reflexion` | verbal self-reflection across trials | trial-to-trial gain |
| Toolformer | 2302.04761 | `agentic_llm/toolformer` | self-supervised tool-call annotation | valid-call rate |
| RAG | 2005.11401 | `agentic_llm/rag` | retriever + reader | hit-rate@k, answer acc |
| LATS / AutoGPT / multi-agent | 2310.04406 | `agentic_llm/multi_agent` | planner–executor loops | task completion |

## Alignment / RL post-training

| Paper | arXiv | Folder | Core idea | Eval |
|-------|-------|--------|-----------|------|
| DPO | 2305.18290 | `agentic_llm/dpo` | closed-form preference loss | preference accuracy, margin |
| KTO | 2402.01306 | `agentic_llm/kto` | Kahneman–Tversky utility for binary feedback | win rate |
| RLHF / Constitutional AI | 2212.08073 | `agentic_llm/rlhf` | reward model + RL / AI feedback | reward score |
| GRPO | 2402.03300 | already in `05_transformers_llm/deepseekmath` | group-relative policy optimisation | mean reward, pass@1 |

## Standard paper folder layout

```
react/
├── paper.yaml
├── README.md
├── config.py
├── model.py            # the algorithm / agent loop
├── tools.py            # mock deterministic tools
├── train.py            # optional (offline RL / DPO / GRPO)
├── eval.py             # task metrics
├── inference.py        # single example demo
├── test_model.py
├── benchmark.py
└── examples/
```

## Agent evaluation metrics

- **success rate** — tasks solved / total
- **tool-call accuracy** — valid tool name, parseable args, executable
- **steps-to-solution** — number of thought/action iterations
- **pass@k** — success in at least one of k samples
- **reflection gain** — score(trial N) − score(trial 0)
- **retrieval hit-rate@k** — gold document in top-k
- **preference margin** — logp(chosen) − logp(rejected)

## Definition of Done

- [ ] each agentic paper has paper.yaml, algorithm, mock tools/env, tests, eval
- [ ] toy tasks deterministic and CPU-only (< 10 s each)
- [ ] eval metrics surfaced in `eval_summary.json` and on the website
- [ ] exercises in `next_steps/exercises/agentic/` stay in sync as
      pedagogical references
