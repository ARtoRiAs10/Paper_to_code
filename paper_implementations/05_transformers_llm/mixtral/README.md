# Mixtral of Experts

Implementation of **Mixtral of Experts** from the paper:
> [Mixtral of Experts](https://arxiv.org/abs/2401.04088) (Jiang et al., 2024)

## Key Features

- **Mixture of Experts (MoE)**: 8 experts per layer, top-2 routing
- **Sparse activation**: Only 13B active params per token (out of 46.7B total)
- **Architecture**: Based on Mistral 7B (SWA + GQA + RoPE + SwiGLU + RMSNorm)
- **Performance**: Matches/outperforms LLaMA 2 70B with 5x fewer active params
- **License**: Apache 2.0

## Architecture

```
Mixtral Block:
├── Attention (Sliding Window + GQA)
│   ├── RMSNorm
│   ├── Multi-head Attention (32 Q heads, 8 KV heads)
│   ├── RoPE (θ=1,000,000)
│   └── Sliding Window (4096)
└── MoE FFN (Top-2 of 8 experts)
    ├── RMSNorm
    ├── Router (Linear gate → top-2)
    ├── 8 Expert SwiGLUs (14,336 hidden dim)
    └── Auxiliary Load Balancing Loss
```

## Quick Start

```python
import torch
from mixtral import Mixtral, MixtralConfig

# Create small model for testing
config = MixtralConfig(
    dim=256,
    n_layers=4,
    n_heads=8,
    n_kv_heads=2,
    vocab_size=1000,
    num_experts=4,
    num_experts_per_tok=2
)
model = Mixtral(config)

# Forward pass
x = torch.randint(0, 1000, (2, 32))
logits, loss, aux_loss = model(x, targets=x)

# Generate
prompt = torch.randint(0, 1000, (1, 10))
generated = model.generate(prompt, max_new_tokens=20, temperature=0.8)

# Load preset config (8x7B)
model_8x7b = Mixtral.from_pretrained_name("8x7B")
print(f"Total params: {model_8x7b.get_num_params():,}")
print(f"Active params/token: {model_8x7b.get_active_params():,}")
```

## Files

| File | Description |
|------|-------------|
| `mixtral.py` | Main implementation |
| `test_mixtral.py` | Unit & integration tests |
| `paper.yaml` | Paper metadata |
| `config.py` | Training configurations |
| `train.py` | Training script |
| `eval.py` | Evaluation script |
| `inference.py` | Inference utilities |
| `benchmark.py` | Benchmarking |
| `examples/` | Example scripts |

## Running Tests

```bash
cd paper_implementations/05_transformers_llm/mixtral
pytest test_mixtral.py -v
```

## Training

```bash
python train.py --config smoke  # Quick CPU test
python train.py --config dev    # Small GPU run
python train.py --config paper  # Full reproduction (multi-GPU)
```

## Model Specifications (from paper)

| Model | Total Params | Active Params | Layers | Experts | Top-k |
|-------|-------------|---------------|--------|---------|-------|
| Mixtral 8x7B | 46.7B | 12.9B | 32 | 8 | 2 |

## MoE Details

- **Router**: Linear layer projecting to 8 logits, softmax, top-2
- **Experts**: 8 independent SwiGLU FFNs (same as Mistral)
- **Load Balancing**: Auxiliary loss encourages uniform expert utilization
- **Inference**: Only 2 experts computed per token → 4x compute savings vs dense

## Citation

```bibtex
@article{jiang2024mixtral,
  title={Mixtral of Experts},
  author={Jiang, Albert Q. and Sablayrolles, Alexandre and Mensch, Arthur and Bamford, Chris and Chaplot, Devendra Singh and de las Casas, Diego and Bressand, Florian and Lengyel, Gianna and Lample, Guillaume and Saulnier, Lucile and others},
  journal={arXiv preprint arXiv:2401.04088},
  year={2024}
}
```

## License

Apache 2.0 (original paper), MIT (this implementation)