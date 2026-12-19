# Exercise 05 — Toolformer

**Paper:** Schick et al. 2023, *Toolformer: Language Models Can Teach
Themselves to Use Tools* (arXiv:2302.04761)

## Idea
1. Propose candidate API calls inside a text span.
2. Execute each candidate with the tool.
3. Keep a call only if inserting `[tool(arg) -> result]` **reduces the loss**.

The toy loss here is binary: `0` if the known answer (`target`) appears in the
text, `1` otherwise.

## Your task
Implement in `exercise.py`:
- `compute_loss(text, target)` → `0.0 if target in text else 1.0`
- `annotate_example(llm, text, target, tools, threshold=0.5)`:
  - get candidates via `llm.propose_api_calls(text)` (dicts with
    `position`, `length`, `tool`, `arg`)
  - apply candidates right-to-left (so positions stay valid)
  - keep a call if `loss_before - loss_after_current >= threshold`
  - return `{'annotated', 'kept_calls', 'loss_before', 'loss_after'}`

## Hints
- Insertion format: `" [<tool>(<arg>) -> <result>]"` right after the pattern span.
- Skip unknown tools and tool exceptions.
- `kept_calls` entries include `position/length/tool/arg/result`.

## Run
```bash
cd next_steps/exercises/agentic/05_toolformer
pytest test_exercise.py -v
EXERCISE_IMPL=exercise pytest test_exercise.py -v
```
