# Xavier / He Initialization

From-scratch `xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`,
`kaiming_normal_` and `init_model` (Glorot & Bengio 2010; He et al. 2015,
arXiv:1502.01852).

- `model.py`: init functions + `TinyInitNet`
- `test_model.py`: variance/bounds checks, gain formula, model init
- Run: `cd paper_implementations/02_deep_learning_foundations/init_schemes && pytest test_model.py -v`
