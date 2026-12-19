# Sprint B — Agentic Exercises: Learn by Building

Hands-on exercises in `next_steps/exercises/agentic/`. Each folder contains:

- `README.md` — the idea, paper reference, your task, hints, run commands
- `exercise.py` — **your starting point** (functions raise `NotImplementedError`)
- `solution.py` — reference implementation (read after trying!)
- `test_exercise.py` — tests; by default they run against `solution.py`.
  To test **your** solver: `EXERCISE_IMPL=exercise pytest test_exercise.py -v`

Everything uses `mock_llm.py` (safe calculator, mock search, deterministic
noisy mock LLM) — **CPU only, no API keys**.

## Why these exercises

Modern agentic LLM systems are built from a small set of composable ideas:

| Exercise | Paper | Idea you will implement |
|----------|-------|--------------------------|
| 01 CoT + Self-Consistency | Wei et al. 2022; Wang et al. 2022 | elicit reasoning, sample, majority vote |
| 02 ReAct | Yao et al. 2022 | interleave Thought → Action → Observation |
| 03 Tree-of-Thoughts | Yao et al. 2023 | search over thoughts with beam/BFS + scoring |
| 04 Reflexion | Shinn et al. 2023 | verbal self-reflection improves later trials |
| 05 Toolformer | Schick et al. 2023 | propose tool calls, keep those that reduce loss |
| 06 RAG | Lewis et al. 2020 | retrieve top-k docs, condition the reader |
| 07 DPO | Rafailov et al. 2023 | closed-form preference loss (no reward model) |
| 08 GRPO | DeepSeekMath 2024 | group-relative advantages + clipped objective |

## Suggested learning workflow

1. Read the exercise `README.md` and the paper's key section.
2. Open `exercise.py`, read the docstrings/hints, try implementing.
3. Run `EXERCISE_IMPL=exercise pytest test_exercise.py` until green.
4. Compare with `solution.py`; note differences in edge cases.
5. Run `python next_steps/exercises/agentic/run_all.py` to see all solutions
   execute end-to-end, and `--check-student` to check your stubs.

## Rubric (self-assessment)

- ⭐ **Understand**: can explain in 3 sentences when to use the method
- ⭐⭐ **Implement**: passes all tests with your own code
- ⭐⭐⭐ **Extend**: change the mock LLM / tool / task and still solve it
- ⭐⭐⭐⭐ **Evaluate**: write a metric and compare two variants
  (e.g., beam=1 vs beam=4 for ToT; k=1 vs k=5 for self-consistency)

## Interactive demos

`site/exercises.html` (built by `scripts/build_site.py`) includes browser-side
labs for CoT voting, the ReAct loop, GRPO advantages and DPO loss so you can
visualise the mechanics without running Python.
