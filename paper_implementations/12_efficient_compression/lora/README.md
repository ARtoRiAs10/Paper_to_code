# LoRA: Low-Rank Adaptation of Large Language Models

Implementation of **LoRA** from the paper:
> [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (Hu et al., 2021)

## Key Features

- **Parameter-efficient fine-tuning**: Freeze pre-trained weights, train only low-rank matrices
- **Massive parameter reduction**: 10,000x fewer trainable parameters (e.g., 0.01% for GPT-3 175B)
- **No inference latency**: Merge LoRA weights into base model after training
- **Universal**: Works with any transformer architecture (LLaMA, BERT, GPT, ViT, etc.)
- **Multiple rank/config options**: Flexible r (rank) and alpha (scaling) hyperparameters

## Architecture

```
LoRA Linear Layer:
┌─────────────────────────────────────┐
│  Input x                            │
└──────────────┬──────────────────────┘
               ▼
        ┌──────────────┐
        │ Base Weight  │ (frozen)
        │ W₀ ∈ ℝ^(d×d) │
        └──────┬───────┘
               ▼
        ┌──────────────┐
        │    x @ W₀^T  │
        └──────┬───────┘
               │
               ▼
        ┌──────────────┐     ┌──────────────┐
        │  LoRA Path   │     │              │
        │  (trainable) │     │              │
        │              │     │              │
        │  x @ A^T     │     │              │
        │  (..., r)    │     │              │
        │      │       │     │              │
        │      ▼       │     │              │
        │  @ B^T       │     │              │
        │  (..., d)    │     │              │
        │      │       │     │              │
        │      ▼       │     │              │
        │  × scaling   │     │              │
        │  (α/r)       │     │              │
        └──────┬───────┘     │              │
               │            │              │
               ▼            │              │
        ┌──────────────┐    │              │
        │    ADD       │◄───┘              │
        └──────┬───────┘                   │
               ▼                            │
        ┌──────────────┐                   │
        │   Output     │                   │
        └──────────────┘                   │
```

## Quick Start

```python
import torch
import torch.nn as nn
from lora import LoRAConfig, LoRAModel, apply_lora, get_lora_config

# Create a model (e.g., LLaMA-style)
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.ModuleDict({
            "q_proj": nn.Linear(4096, 4096),
            "k_proj": nn.Linear(4096, 4096),
            "v_proj": nn.Linear(4096, 4096),
            "o_proj": nn.Linear(4096, 4096),
        })
        self.ffn = nn.ModuleDict({
            "gate_proj": nn.Linear(4096, 11008),
            "up_proj": nn.Linear(4096, 11008),
            "down_proj": nn.Linear(11008, 4096),
        })
    
    def forward(self, x):
        # ... forward pass
        pass

model = MyModel()

# Apply LoRA with default config for LLaMA
config = get_lora_config("llama", r=8, alpha=16)
lora_model = LoRAModel(model, config)

print(f"Trainable params: {lora_model.get_trainable_params():,}")
# Trainable params: ~4.2M (vs 7B total = 0.06%)

# Train
optimizer = torch.optim.AdamW(lora_model.parameters(), lr=1e-4)
for batch in dataloader:
    loss = lora_model(batch).loss
    loss.backward()
    optimizer.step()

# Merge weights for inference (no latency!)
lora_model.merge_weights()

# Save only LoRA weights (small checkpoint)
from lora import save_lora_weights
save_lora_weights(lora_model, "lora_adapter.pt")  # ~16 MB vs 13 GB
```

## Files

| File | Description |
|------|-------------|
| `lora.py` | Main implementation (LoRALinear, LoRAModel, utilities) |
| `test_lora.py` | 19 unit & integration tests |
| `paper.yaml` | Paper metadata |
| `config.py` | Training configurations |
| `train.py` | Training script |
| `eval.py` | Evaluation script |
| `inference.py` | Inference utilities |
| `benchmark.py` | Benchmarking |
| `examples/` | Example scripts |

## Running Tests

```bash
cd paper_implementations/12_efficient_compression/lora
pytest test_lora.py -v
```

## Configuration

```python
@dataclass
class LoRAConfig:
    r: int = 8                    # Rank of low-rank matrices
    alpha: float = 16.0           # Scaling factor (alpha/r)
    dropout: float = 0.0          # Dropout on LoRA layers
    target_modules: List[str] = [ # Modules to apply LoRA
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ]
    bias: str = "none"            # "none", "all", "lora_only"
    init_method: str = "gaussian" # "gaussian", "loftq"
```

## Preset Configurations

```python
# LLaMA / Mistral / Mixtral
get_lora_config("llama", r=8, alpha=16)
# target_modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj

# GPT-2
get_lora_config("gpt2", r=8, alpha=16)
# target_modules: c_attn, c_proj, c_fc

# BERT
get_lora_config("bert", r=8, alpha=16)
# target_modules: query, key, value, dense

# ViT
get_lora_config("vit", r=8, alpha=16)
# target_modules: qkv, proj, fc1, fc2
```

## Key Methods

| Method | Description |
|--------|-------------|
| `LoRAModel(base_model, config)` | Wrap model with LoRA |
| `apply_lora(model, r, alpha)` | Quick apply with auto target detection |
| `model.merge_weights()` | Merge LoRA into base weights (inference) |
| `model.unmerge_weights()` | Restore base weights (resume training) |
| `save_lora_weights(model, path)` | Save only LoRA params |
| `load_lora_weights(model, path)` | Load LoRA params |
| `model.get_trainable_params()` | Count trainable parameters |
| `model.print_trainable_params()` | Print parameter statistics |

## Parameter Efficiency Example

| Model | Total Params | LoRA Params (r=8) | Trainable % |
|-------|-------------|-------------------|-------------|
| LLaMA 7B | 6.7B | 4.2M | 0.06% |
| LLaMA 13B | 13B | 5.6M | 0.04% |
| LLaMA 70B | 70B | 12M | 0.02% |
| GPT-3 175B | 175B | 18M | 0.01% |

## Citation

```bibtex
@article{hu2021lora,
  title={LoRA: Low-Rank Adaptation of Large Language Models},
  author={Hu, Edward J. and Shen, Yelong and Wallis, Phillip and Allen-Zhu, Zeyuan and Li, Yuanzhi and Wang, Shean and Wang, Lu and Chen, Weizhu},
  journal={arXiv preprint arXiv:2106.09685},
  year={2021}
}
```

## License

MIT (this implementation)