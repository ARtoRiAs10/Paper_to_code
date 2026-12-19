# DoRA: Weight-Decomposed Low-Rank Adaptation

Implementation of **DoRA** (arXiv:2402.09353).

## Key idea
Decompose a pre-trained weight into **magnitude** and **direction**:

```
W = m * V / ||V||_c
```

Apply LoRA to the direction only and learn magnitude as a separate parameter:

```
W' = m * (W_0 + BA) / ||W_0 + BA||_c
```

This behaves more like full fine-tuning than LoRA and performs better at the
same parameter budget.

## Usage
```python
from dora import DoRAConfig, DoRALinear, apply_dora
layer = DoRALinear(64, 128, DoRAConfig(r=4, alpha=8))
y = layer(torch.randn(2, 10, 64))
```

## Tests
```bash
pytest test_dora.py -v
```
