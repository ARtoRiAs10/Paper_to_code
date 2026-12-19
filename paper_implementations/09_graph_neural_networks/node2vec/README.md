# node2vec

Grover & Leskovec 2016, arXiv:1607.00653.

- `model.py`: `transition_probs` / `transition_weights` (second-order biased
  transition with return parameter `p` and in-out parameter `q`),
  `node2vec_walk`, `generate_walks`
- `test_model.py`: probability normalisation, 1/p and 1/q weights, p effect,
  walk validity/determinism, walk count
- Run: `cd paper_implementations/09_graph_neural_networks/node2vec && pytest test_model.py -v`
