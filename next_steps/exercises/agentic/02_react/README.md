# Exercise 02 — ReAct (Reason + Act)

**Paper:** Yao et al. 2022, *ReAct: Synergizing Reasoning and Acting in Language
Models* (arXiv:2210.03629)

## Idea
The model alternates:
```
Thought: I should search for the capital of France.
Action: search[capital of France]
Observation: Paris
Thought: I have the result.
Final Answer: Paris
```

## Your task
Implement in `exercise.py`:
- `parse_action(text)` → `(tool, arg)` from `Action: tool[arg]`
- `parse_final_answer(text)` → string or `None`
- `ReActAgent.run(question)` → loop until `final_answer`, executing tools and
  appending observations to the scratchpad. Return
  `{'answer', 'success', 'steps', 'trajectory'}`; stop after `max_steps`.

## Hints
- `MockReActLLM.next_step(question, scratchpad)` returns a dict:
  `{'thought', 'action', 'action_input', 'final_answer'}`.
- Read `Observation:` lines from the scratchpad (the mock uses them for step 2).
- On unknown tool / tool exception, record an error string as the observation.
- Trajectory entry keys: `step, thought, action, action_input, observation,
  final_answer`.

## Run
```bash
cd next_steps/exercises/agentic/02_react
pytest test_exercise.py -v
EXERCISE_IMPL=exercise pytest test_exercise.py -v
```
