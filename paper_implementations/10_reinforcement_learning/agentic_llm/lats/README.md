# LATS — Language Agent Tree Search

Zhou et al. 2023, arXiv:2310.04406.

- `model.py`: `LATSNode`, `uct_score` (MCTS UCT selection), `MockLATSLlm`
  (toy line-world actions/step/evaluate), `lats_search` (select → expand →
  evaluate → backpropagate)
- `test_model.py`: UCT formula/unvisited, goal found, nodes expanded + visit
  counts, determinism, action bounds
- Run: `cd paper_implementations/10_reinforcement_learning/agentic_llm/lats && pytest test_model.py -v`
