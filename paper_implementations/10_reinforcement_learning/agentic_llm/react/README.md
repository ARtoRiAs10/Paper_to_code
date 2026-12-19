# ReAct

Yao et al. 2022, arXiv:2210.03629.

- `model.py`: safe calculator, mock search, `MockReActLLM`, `parse_action`,
  `parse_final_answer`, `ReActAgent`
- `test_model.py`: action parsing, single/multi-step tool use, max steps, errors
- Run: `cd paper_implementations/10_reinforcement_learning/agentic_llm/react && pytest test_model.py -v`
