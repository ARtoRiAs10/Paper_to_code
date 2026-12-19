# Tree-of-Thoughts

Yao et al. 2023, arXiv:2305.10601.

- `model.py`: `grid_neighbors`, `manhattan`, `beam_search`, `tot_search`,
  `MockToTLLM`
- `test_model.py`: shortest path, beam widths, depth limit, LLM adapter
- Run: `cd paper_implementations/10_reinforcement_learning/agentic_llm/tree_of_thoughts && pytest test_model.py -v`
