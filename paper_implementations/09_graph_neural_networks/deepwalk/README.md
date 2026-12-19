# DeepWalk

Perozzi et al. 2014, arXiv:1403.6652.

- `model.py`: `random_walk`, `generate_walks`, `cooccurrence_matrix`,
  `pmi_matrix` (PPMI), `deepwalk_embeddings` (walk co-occurrence → PPMI → SVD),
  `cosine_similarity`
- `test_model.py`: walk validity/length, determinism, co-occurrence counts,
  PMI finite, embeddings shape, community structure
- Run: `cd paper_implementations/09_graph_neural_networks/deepwalk && pytest test_model.py -v`
