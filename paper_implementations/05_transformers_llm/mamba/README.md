# Mamba: Linear-Time Sequence Modeling with Selective State Spaces

Implementation of **Mamba** from the paper:
> [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) (Gu & Dao, 2023)

## Key Features

- **Selective State Spaces (S6)**: Input-dependent SSM parameters (B, C, Δ)
- **Linear-time complexity**: O(L) training and O(1) inference per token
- **Hardware-aware parallel scan**: Efficient associative scan algorithm
- **No attention**: Replaces quadratic attention with selective SSM
- **Long context**: Handles unlimited context length efficiently
- **Matches Transformer quality**: On language modeling benchmarks

## Architecture

```
Mamba Block:
├── RMSNorm
├── In-Projection (x, z, dt, B, C)
├── Conv1D (depthwise, local context)
├── SiLU
├── Selective SSM (S6)
│   ├── Discretization (Δ)
│   ├── A (state transition)
│   ├── B, C (input/output projections)
│   └── Parallel Scan / Recurrent Step
├── SiLU (gate from z)
├── Out-Projection
└── Residual
```

## Quick Start

```python
import torch
from mamba import Mamba, MambaConfig

# Create small model for testing
config = MambaConfig(
    d_model=256,
    n_layers=4,
    vocab_size=1000,
    d_state=16,
    d_conv=4,
    expand=2
)
model = Mamba(config)

# Forward pass (parallel)
x = torch.randint(0, 1000, (2, 32))
logits, loss = model(x, targets=x)

# Generate using recurrent mode (O(1) per token)
prompt = torch.randint(0, 1000, (1, 10))
generated = model.generate(prompt, max_new_tokens=20, temperature=0.8)

# Load preset config
model_130m = Mamba.from_pretrained_name("130M")
print(f"Params: {model_130m.get_num_params():,}")
```

## Files

| File | Description |
|------|-------------|
| `mamba.py` | Main implementation |
| `test_mamba.py` | Unit & integration tests |
| `paper.yaml` | Paper metadata |
| `config.py` | Training configurations |
| `train.py` | Training script |
| `eval.py` | Evaluation script |
| `inference.py` | Inference utilities |
| `benchmark.py` | Benchmarking |
| `examples/` | Example scripts |

## Running Tests

```bash
cd paper_implementations/05_transformers_llm/mamba
pytest test_mamba.py -v
```

## Training

```bash
python train.py --config smoke  # Quick CPU test
python train.py --config dev    # Small GPU run
python train.py --config paper  # Full reproduction (multi-GPU)
```

## Model Specifications (from paper)

| Model | d_model | Layers | d_state | d_conv | Expand | Params |
|-------|---------|--------|---------|--------|--------|--------|
| Mamba-130M | 768 | 24 | 16 | 4 | 2 | ~130M |
| Mamba-370M | 1024 | 24 | 16 | 4 | 2 | ~370M |
| Mamba-790M | 1536 | 24 | 16 | 4 | 2 | ~790M |
| Mamba-1.4B | 2048 | 24 | 16 | 4 | 2 | ~1.4B |
| Mamba-2.8B | 2560 | 48 | 16 | 4 | 2 | ~2.8B |

## Key Concepts

### Selective State Spaces (S6)
Unlike traditional SSMs (S4) with fixed A, B, C matrices, Mamba makes B, C, and Δ **input-dependent**:
- **Δ (delta)**: Controls timescale/step size (input-dependent)
- **B**: Input projection (input-dependent)  
- **C**: Output projection (input-dependent)
- **A**: State transition (fixed, initialized log-space)

### Parallel Scan (Associative Scan)
Training uses parallel scan algorithm for O(L) time:
```
h_t = A_t * h_{t-1} + B_t * u_t
y_t = C_t * h_t + D * u_t
```
This is computed in parallel using associative scan (like prefix sum).

### Recurrent Inference
Inference runs in recurrent mode with O(1) per token:
- Maintains `conv_state` (for Conv1D) and `ssm_state` (for SSM)
- No KV cache needed (unlike Transformers)
- Constant memory regardless of sequence length

## Citation

```bibtex
@article{gu2023mamba,
  title={Mamba: Linear-Time Sequence Modeling with Selective State Spaces},
  author={Gu, Albert and Dao, Tri},
  journal={arXiv preprint arXiv:2312.00752},
  year={2023}
}
```

## License

Apache 2.0 (original paper), MIT (this implementation)