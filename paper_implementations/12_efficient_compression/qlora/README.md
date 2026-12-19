# QLoRA: Efficient Finetuning of Quantized LLMs

Implementation of **QLoRA** from the paper:
> [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (Dettmers et al., 2023)

## Key Features

- **4-bit NormalFloat (NF4)**: Information-theoretically optimal 4-bit quantization for normally distributed weights
- **Double Quantization**: Quantizes the quantization constants themselves (~0.4 bits/param savings)
- **Paged Optimizers**: CPU offloading for optimizer states to handle memory spikes
- **LoRA on 4-bit weights**: Trains only low-rank adapters on frozen quantized weights
- **Single GPU 65B**: Enables finetuning 65B models on a single 48GB GPU

## Architecture

```
QLoRA = 4-bit Quantized Base + LoRA Adapters

┌─────────────────────────────────────────┐
│  Input x                                │
└──────────────┬──────────────────────────┘
               ▼
┌──────────────────────────┐    ┌─────────────────┐
│  4-bit NF4 Weight        │    │  LoRA Adapter   │
│  (frozen, quantized)     │    │  (trainable)    │
│  W_q = quantize(W₀)      │    │  x @ A^T @ B^T  │
└──────────┬───────────────┘    └────────┬────────┘
           │                             │
           ▼                             ▼
      dequantize (on-the-fly)      × scaling (α/r)
           │                             │
           └──────────┬──────────────────┘
                      ▼
                 ┌─────────┐
                 │   ADD   │
                 └────┬────┘
                      ▼
                 Output
```

## Quick Start

```python
import torch
import torch.nn as nn
from qlora import QLoRAConfig, QLoRAModel, apply_qlora

# Create a model
model = nn.Sequential(
    nn.Linear(256, 512),
    nn.ReLU(),
    nn.Linear(512, 256),
)

# Apply QLoRA (4-bit quantization + LoRA)
qlora_model = apply_qlora(
    model,
    r=4,           # LoRA rank
    alpha=8,       # LoRA scaling
    bits=4,        # 4-bit quantization
    block_size=64, # NF4 block size
    double_quant=True,
)

# Train only LoRA params
optimizer = torch.optim.AdamW(
    [p for p in qlora_model.parameters() if p.requires_grad],
    lr=1e-4
)

x = torch.randn(2, 10, 256)
out = qlora_model(x)

# Save only LoRA + quantized weights
from qlora import save_qlora_weights, load_qlora_weights
save_qlora_weights(qlora_model, "qlora_model.pt")
```

## Files

| File | Description |
|------|-------------|
| `qlora.py` | Main implementation (NF4, double quant, QLoRALinear, QLoRAModel) |
| `test_qlora.py` | 15 unit & integration tests |
| `paper.yaml` | Paper metadata |
| `README.md` | This documentation |

## Running Tests

```bash
cd paper_implementations/12_efficient_compression/qlora
pytest test_qlora.py -v
```

## Key Concepts

### NF4 Quantization
NormalFloat4 assumes weights are normally distributed (mean 0, std σ). Instead of uniform quantization, it uses 16 quantile values:
```
NF4_VALUES = [-1.0, -0.696, -0.525, -0.395, -0.284, -0.185, -0.091, 0.0,
               0.080,  0.161,  0.246,  0.338,  0.441,  0.563,  0.723, 1.0]
```
Each value is stored in 4 bits, packed 2 per byte.

### Double Quantization
Instead of storing FP32 absmax values (32 bits per 64 weights), QLoRA quantizes absmax to 8 bits, saving ~0.4 bits/parameter. For a 65B model, that's ~3GB saved.

### Memory Savings
| Model | FP16 | QLoRA (4-bit) |
|-------|------|---------------|
| LLaMA 7B | 13 GB | 3.5 GB |
| LLaMA 13B | 26 GB | 6.5 GB |
| LLaMA 65B | 130 GB | 33 GB |

## Citation

```bibtex
@inproceedings{dettmers2023qlora,
  title={QLoRA: Efficient Finetuning of Quantized LLMs},
  author={Dettmers, Tim and Pagnoni, Artidoro and Holtzman, Ari and Zettlemoyer, Luke},
  booktitle={Advances in Neural Information Processing Systems},
  year={2023}
}
```

## License

MIT (this implementation)