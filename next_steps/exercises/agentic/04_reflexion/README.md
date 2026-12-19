# Exercise 04 — Reflexion

**Paper:** Shinn et al. 2023, *Reflexion: Language Agents with Verbal
Reinforcement Learning* (arXiv:2303.11366)

## Idea
Instead of updating weights, the agent keeps a **verbal memory of mistakes**:
```
trial 1: guess 1 -> "too low"   -> reflect: "guess 1 was too low, try higher"
trial 2: guess 3 -> "too low"   -> reflect: "guess 3 was too low, try higher"
trial 3: guess 4 -> "correct"   -> success
```
The baseline without reflections repeats the same mistake.

## Your task
Implement in `exercise.py`:
- `run_reflexion(env, llm, max_trials=4)` — loop trials, call
  `llm.act(reflections)`, `env.step(guess)`, and on failure append
  `llm.reflect(guess, feedback, False)` to the reflection list.
  Return `{'success', 'num_trials', 'trials', 'reflections'}`.
- `run_no_reflection(env, llm, max_trials=4)` — same loop but always call
  `llm.act([])`; the baseline.

## Hints
- `MockReflexiveLLM` starts at `low`, then binary-searches using the last
  reflection's "higher"/"lower" words.
- Stop immediately when `env.step` returns `done=True`.
- Record trials as `{'trial', 'guess', 'feedback', 'done'}`.

## Run
```bash
cd next_steps/exercises/agentic/04_reflexion
pytest test_exercise.py -v
EXERCISE_IMPL=exercise pytest test_exercise.py -v
```
