# Toolformer

Schick et al. 2023, arXiv:2302.04761.

- `model.py`: `CalculatorTool`/`SearchTool` (safe mock APIs),
  `MockToolformerLLM.propose_api_calls`, `compute_loss`,
  `annotate_example` (insert `[tool(arg) -> result]` only when loss drops by
  ≥ threshold)
- `test_model.py`: loss, kept helpful calculator/search calls, dropped
  unhelpful calls, unknown tool skip
- Run: `cd paper_implementations/10_reinforcement_learning/agentic_llm/toolformer && pytest test_model.py -v`
