# Reflexion

Shinn et al. 2023, arXiv:2303.11366.

- `model.py`: `NumberGuessEnv`, `MockReflexiveLLM`, `run_reflexion`,
  `run_no_reflection`
- `test_model.py`: env feedback, reflection improves trials, memory growth, baseline
- Run: `cd paper_implementations/10_reinforcement_learning/agentic_llm/reflexion && pytest test_model.py -v`
