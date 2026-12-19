# Chain-of-Thought + Self-Consistency

Wei et al. 2022 (arXiv:2201.11903) and Wang et al. 2022 (arXiv:2203.11171).

- `model.py`: `build_cot_prompt`, `extract_answer`, `majority_vote`,
  `MockMathLLM`, `solve_with_consistency`
- `test_model.py`: prompt cue, answer parsing, voting, majority recovery
- Run: `cd paper_implementations/10_reinforcement_learning/agentic_llm/cot_self_consistency && pytest test_model.py -v`
