# EGNN — E(n) Equivariant GNN

Satorras, Hoogeboom & Welling 2021, arXiv:2102.09844.

- `model.py`: `EGNNLayer` (invariant messages from `||x_i-x_j||²`, invariant
  attention weights, equivariant coordinate update `x_i + Σ w_ij (x_i - x_j)`),
  `EGNN` stack
- `test_model.py`: shapes/gradients, translation & rotation equivariance,
  permutation equivariance, invariant scalar output
- Run: `cd paper_implementations/09_graph_neural_networks/egnn && pytest test_model.py -v`
