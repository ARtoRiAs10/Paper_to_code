# GCN — Graph Convolutional Networks

Kipf & Welling 2017, arXiv:1609.02907.

- `model.py`: `normalize_adj` (D^-1/2 (A+I) D^-1/2), `GCNLayer`, 2-layer `GCN`
- `test_model.py`: normalisation, shapes, gradients, toy-graph overfit
- Run: `cd paper_implementations/09_graph_neural_networks/gcn && pytest test_model.py -v`
