# Ring Attention with Blockwise Transformers for Near-Infinite Context

Implementation of **Ring Attention** from the paper:
> [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889) (Liu et al., 2023)

## Key Features

- **Ring communication**: Distributes sequences across devices in a ring topology
- **Blockwise attention**: Processes attention in blocks to reduce memory
- **Online softmax**: Exact attention without materializing N×N matrix
- **Near-infinite context**: Memory scales linearly with sequence length
- **Communication overlap**: Hides communication behind attention computation

## Algorithm

```
Ring Attention (4 devices, sequence split into 4 chunks):

Device 0: Q₀, K₀, V₀  ──→  receives K₃,V₃  ──→  K₂,V₂  ──→  K₁,V₁
Device 1: Q₁, K₁, V₁  ──→  receives K₀,V₀  ──→  K₃,V₃  ──→  K₂,V₂
Device 2: Q₂, K₂, V₂  ──→  receives K₁,V₁  ──→  K₀,V₀  ──→  K₃,V₃
Device 3: Q₃, K₃, V₃  ──→  receives K₂,V₂  ──→  K₁,V₁  ──→  K₀,V₀

Each device:
1. Computes attention(Q_local, K_current)
2. Updates online softmax (m, l, O)
3. Sends K_current to next device, receives K from previous
4. Repeats ring_size times
```

## Quick Start

```python
import torch
from ring_attention import RingAttention, BlockwiseAttention

# Ring Attention module
attn = RingAttention(d_model=256, n_heads=8, ring_size=4)
x = torch.randn(2, 128, 256)  # sequence split into 4 chunks of 32
out = attn(x, x, x)  # (2, 128, 256)

# Blockwise Attention (single device)
block_attn = BlockwiseAttention(d_model=256, n_heads=8, block_size=32)
out = block_attn(x)
```

## Files

| File | Description |
|------|-------------|
| `ring_attention.py` | Core implementation (Ring + Blockwise attention) |
| `test_ring_attention.py` | 11 tests (correctness, ring sizes, gradients) |
| `paper.yaml` | Paper metadata |
| `README.md` | This documentation |

## Running Tests

```bash
cd paper_implementations/12_efficient_compression/ring_attention
pytest test_ring_attention.py -v
```

## Verification

Blockwise attention is verified against standard attention:

```python
from ring_attention import BlockwiseAttention
attn = BlockwiseAttention(d_model=128, n_heads=4, block_size=32)
x = torch.randn(2, 64, 128)
out = attn(x)
# Matches standard attention to < 1e-4 ✓
```

## Key Concepts

### Online Softmax
Instead of computing full softmax, maintain running statistics:
- `m`: running max
- `l`: running sum of exp
- `O`: running output

Each block updates these incrementally:
```
m_new = max(m, max(scores))
O = O * exp(m - m_new) + exp(scores - m_new) @ V
l = l * exp(m - m_new) + sum(exp(scores - m_new))
```

### Ring Communication
In distributed training, each device holds one chunk and passes K/V around the ring. This enables training on sequences much longer than a single device's memory.

## Citation

```bibtex
@article{liu2023ring,
  title={Ring Attention with Blockwise Transformers for Near-Infinite Context},
  author={Liu, Hao and Zaharia, Matei and Abbeel, Pieter},
  journal={arXiv preprint arXiv:2310.01889},
  year={2023}
}
```

## License

MIT (this implementation)