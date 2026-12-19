# GAT — Graph Attention Networks

Veličković et al. 2018, arXiv:1710.10903.

- `model.py`: `GATLayer` (additive attention + neighbour softmax + self-loops),
  2-layer `GAT` returning logits and attention weights
- `test_model.py`: attention normalisation and sparsity, shapes, gradients, toy overfit
- Run: `cd paper_implementations/09_graph_neural_networks/gat && pytest test_model.py -v`
