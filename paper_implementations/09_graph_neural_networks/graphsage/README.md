# GraphSAGE

Hamilton, Ying & Leskovec 2017, arXiv:1706.02216.

- `model.py`: `SageConv` (self + mean-aggregated neighbour transform),
  `GraphSAGE` (2 layers), `build_model`
- `test_model.py`: manual mean aggregation, isolated nodes, shapes, gradients, overfit
- Run: `cd paper_implementations/09_graph_neural_networks/graphsage && pytest test_model.py -v`
