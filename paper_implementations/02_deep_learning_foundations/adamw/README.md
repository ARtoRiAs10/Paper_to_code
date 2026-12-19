# Adam / AdamW

Implementation of Adam (Kingma & Ba 2015, arXiv:1412.6980) and AdamW
(Loshchilov & Hutter 2019, arXiv:1711.05101) written from scratch.

- `model.py`: custom `Adam` / `AdamW` optimizers + toy `TinyMLP`
- `test_model.py`: matches `torch.optim`, decoupled decay, bias correction, convergence
- Run: `cd paper_implementations/02_deep_learning_foundations/adamw && pytest test_model.py -v`
