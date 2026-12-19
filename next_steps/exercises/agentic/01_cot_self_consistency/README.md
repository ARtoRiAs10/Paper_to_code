# Exercise 01 — Chain-of-Thought + Self-Consistency

**Papers:** Wei et al. 2022 (CoT, arXiv:2201.11903) · Wang et al. 2022
(Self-Consistency, arXiv:2203.11171)

## Idea
1. **CoT**: prompt the model to "think step by step" before giving the answer.
2. **Self-Consistency**: sample `k` diverse reasoning traces, extract each final
   answer, and take a **majority vote** (instead of greedy decoding).

## Your task
Implement (see `exercise.py`):
- `build_cot_prompt(question)`
- `extract_answer(text)`
- `majority_vote(answers)`
- `solve_with_consistency(question, llm, k=5)`

## Hints
- `MockLLM.generate(prompt, seed=i, temperature=1.0)` simulates sampling; with
  `seed % 4 == 3` the mock produces a deliberately noisy answer, so `k=5`
  gives 4 correct / 1 wrong — majority vote recovers the right answer.
- Ties in `majority_vote`: break lexicographically (sorted) for determinism.
- Parse `Answer: X` / `Final Answer: X` / `#### X`; fall back to last number.

## Run
```bash
cd next_steps/exercises/agentic/01_cot_self_consistency
pytest test_exercise.py -v                       # reference solution
EXERCISE_IMPL=exercise pytest test_exercise.py -v  # your implementation
```
