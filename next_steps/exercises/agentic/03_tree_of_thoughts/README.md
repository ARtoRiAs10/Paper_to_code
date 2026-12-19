# Exercise 03 — Tree-of-Thoughts (ToT)

**Paper:** Yao et al. 2023, *Tree of Thoughts: Deliberate Problem Solving with
Large Language Models* (arXiv:2305.10601)

## Idea
Instead of one linear reasoning chain, explore a **tree of thought states**:
- `propose_fn(state)` → candidate next thoughts
- `score_fn(state, goal)` → how promising a thought is
- keep the top `beam_width` states at each depth, expand up to `max_depth`

## Your task
Implement in `exercise.py`:
- `beam_search(start, goal, propose_fn, score_fn, beam_width=2, max_depth=6)`
  returning `{'path', 'nodes_expanded', 'success', 'depth'}`
- `tot_search(llm, start, goal, beam_width, max_depth)` using
  `llm.propose_thoughts(state)` and `llm.score_thought(state, goal)`

The toy problem is a 2-D grid: states are `(x, y)` tuples, `propose_fn` returns
neighbors (`grid_neighbors`), `score_fn` is negative Manhattan distance.

## Hints
- Return immediately when a candidate equals `goal`.
- Deduplicate states within a depth to avoid expanding the same thought twice.
- Sort candidates by `(-score, path)` for deterministic tie-breaking.
- `nodes_expanded` counts every candidate state generated.
- `beam_width=1` is greedy search; wider beams explore more.

## Extend
Try a real ToT puzzle (e.g., 24-game) or compare beam widths 1/2/4 on
`nodes_expanded` vs success.

## Run
```bash
cd next_steps/exercises/agentic/03_tree_of_thoughts
pytest test_exercise.py -v
EXERCISE_IMPL=exercise pytest test_exercise.py -v
```
