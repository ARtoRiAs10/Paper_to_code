# GIN — Graph Isomorphism Network

Xu et al. 2018, arXiv:1810.00826.

- `model.py`: `GINLayer` (`MLP((1+eps)·h_i + Σ_j h_j)`), `GIN` with sum-readout
  `graph_embedding`
- `test_model.py`: aggregation formula, shapes/gradients, permutation
  equivariance/invariance, sum expressiveness, toy overfit
- Run: `cd paper_implementations/09_graph_neural_networks/gin && pytest test_model.py -v`
