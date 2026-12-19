# Mixture-of-Depths: Dynamically Allocating Compute

Implementation of **Mixture-of-Depths (MoD)** (arXiv:2404.02258).

## Key idea
A learned router selects the top-`k` tokens in each block (static compute
budget = `capacity_factor * seq_len`). Selected tokens pass through a
transformer block; the rest skip it via the residual path.

```
mask = TopK(gate(x), k)
y = x + mask * (Block(x) - x)
```

This cuts FLOPs by ~50% at equal quality.

## Usage
```python
from mixture_of_depths import MoDConfig, MoDModel
cfg = MoDConfig(dim=128, n_layers=2, n_heads=4, vocab_size=1000, capacity_factor=0.5)
logits, loss, aux = MoDModel(cfg)(tokens, targets=tokens)
```

## Tests
```bash
pytest test_mixture_of_depths.py -v
```
