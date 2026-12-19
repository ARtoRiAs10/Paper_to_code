# FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning

Implementation of **FlashAttention-2** from the paper:
> [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691) (Dao, 2023)

## Key Features

- **Tiled attention**: Processes Q, K, V in blocks to avoid materializing the full N×N attention matrix
- **Online softmax**: Computes exact softmax incrementally across tiles (no approximation)
- **O(N) memory**: Memory scales linearly with sequence length instead of quadratically
- **Exact attention**: Mathematically identical to standard attention
- **Better parallelism**: Improved work partitioning for GPU efficiency

## Algorithm

```
Standard Attention (O(N²) memory):
  S = Q @ K^T           # N×N matrix (HUGE!)
  P = softmax(S)
  O = P @ V

FlashAttention-2 (O(N) memory, tiled):
  for each Q block Q_i:
    m = -inf, l = 0, O = 0
    for each K/V block (K_j, V_j):
      S_ij = Q_i @ K_j^T / sqrt(d)
      # Online softmax update:
      m_new = max(m, max(S_ij))
      O = O * exp(m - m_new) + exp(S_ij - m_new) @ V_j
      l = l * exp(m - m_new) + sum(exp(S_ij - m_new))
      m = m_new
    O_i = O / l
```

## Quick Start

```python
import torch
from flash_attention_2 import flash_attention_2, FlashAttention2

# Direct function
Q = torch.randn(2, 4, 128, 64)  # (B, H, L, D)
K = torch.randn(2, 4, 128, 64)
V = torch.randn(2, 4, 128, 64)

out = flash_attention_2(Q, K, V, causal=True)

# Module
attn = FlashAttention2(d_model=256, n_heads=8)
q = torch.randn(2, 64, 256)  # (B, L, D)
k = torch.randn(2, 64, 256)
v = torch.randn(2, 64, 256)
out = attn(q, k, v)
```

## Files

| File | Description |
|------|-------------|
| `flash_attention_2.py` | Core implementation (tiled attention + online softmax) |
| `test_flash_attention_2.py` | 13 tests (correctness, block sizes, gradients) |
| `paper.yaml` | Paper metadata |
| `README.md` | This documentation |

## Running Tests

```bash
cd paper_implementations/12_efficient_compression/flash_attention_2
pytest test_flash_attention_2.py -v
```

## Verification

The implementation is verified against standard attention:

```python
from flash_attention_2 import verify_flash_attention

flash_out, ref_out, max_diff = verify_flash_attention(
    B=2, H=4, L=128, D=64, causal=True,
    block_size_q=32, block_size_k=32
)
# max_diff < 1e-5 ✓ (mathematically identical)
```

## Performance Notes

This PyTorch implementation demonstrates the FlashAttention-2 algorithm (tiling + online softmax) for educational purposes. For production speedups, the actual paper uses custom CUDA kernels (available in `flash-attn` package).

The key algorithmic benefits demonstrated here:
1. Memory reduced from O(N²) to O(N × block_size)
2. Exact computation (verified against standard attention)
3. Works with arbitrary block sizes

## Citation

```bibtex
@inproceedings{dao2023flashattention2,
  title={FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning},
  author={Dao, Tri},
  booktitle={International Conference on Learning Representations},
  year={2024}
}
```

## License

MIT (this implementation)