# Mistral 7B

Implementation of **Mistral 7B** from the paper:
> [Mistral 7B](https://arxiv.org/abs/2310.06825) (Jiang et al., 2023)

## Key Features

- **Sliding Window Attention (SWA)**: Attention limited to fixed window (4096 tokens)
- **Grouped-Query Attention (GQA)**: 32 query heads share 8 KV heads (4:1 ratio)
- **Rolling buffer cache**: Efficient SWA inference
- **RoPE with θ=1,000,000**: Different from LLaMA's 10,000
- **SwiGLU + RMSNorm**: Same as LLaMA
- **Best 7B model**: Outperforms LLaMA 2 13B on benchmarks
- **License**: Apache 2.0

## Architecture

```
Mistral Block:
├── RMSNorm
├── Sliding Window Attention (GQA)
│   ├── 32 Q heads, 8 KV heads (4x GQA)
│   ├── RoPE (θ=1,000,000)
│   └── Sliding Window (4096)
├── RMSNorm
└── SwiGLU FFN (14,336 hidden dim)
```

## Quick Start

```python
import torch
from mistral import Mistral, MistralConfig

# Create small model for testing
config = MistralConfig(
    dim=256,
    n_layers=4,
    n_heads=8,
    n_kv_heads=2,
    vocab_size=1000,
    sliding_window=256
)
model = Mistral(config)

# Forward pass
x = torch.randint(0, 1000, (2, 32))
logits, loss = model(x, targets=x)

# Generate
prompt = torch.randint(0, 1000, (1, 10))
generated = model.generate(prompt, max_new_tokens=20, temperature=0.8)

# Load preset config (7B)
model_7b = Mistral.from_pretrained_name("7B")
print(f"Params: {model_7b.get_num_params():,}")
print(f"GQA: {model_7b.config.n_kv_heads} KV heads")
print(f"SWA window: {model_7b.config.sliding_window}")
```

## Files

| File | Description |
|------|-------------|
| `mistral.py` | Main implementation |
| `test_mistral.py` | Unit & integration tests |
| `paper.yaml` | Paper metadata |
| `config.py` | Training configurations |
| `train.py` | Training script |
| `eval.py` | Evaluation script |
| `inference.py` | Inference utilities |
| `benchmark.py` | Benchmarking |
| `examples/` | Example scripts |

## Running Tests

```bash
cd paper_implementations/05_transformers_llm/mistral
pytest test_mistral.py -v
```

## Training

```bash
python train.py --config smoke  # Quick CPU test
python train.py --config dev    # Small GPU run
python train.py --config paper  # Full reproduction (multi-GPU)
```

## Model Specifications (from paper)

| Model | Params | Layers | Heads | KV Heads | SWA Window | Hidden Dim |
|-------|--------|--------|-------|----------|------------|------------|
| Mistral 7B | 7.3B | 32 | 32 | 8 | 4096 | 14,336 |

## Key Differences from LLaMA

| Feature | LLaMA | Mistral |
|---------|-------|---------|
| Attention | Full causal | Sliding Window (4096) |
| GQA | No (MHA) | Yes (8 KV heads) |
| RoPE θ | 10,000 | 1,000,000 |
| FFN hidden | ~11,008 | 14,336 (fixed) |
| License | Custom | Apache 2.0 |

## Citation

```bibtex
@article{jiang2023mistral,
  title={Mistral 7B},
  author={Jiang, Albert Q. and Sablayrolles, Alexandre and Mensch, Arthur and Bamford, Chris and Chaplot, Devendra Singh and de las Casas, Diego and Bressand, Florian and Lengyel, Gianna and Lample, Guillaume and Saulnier, Lucile and others},
  journal={arXiv preprint arXiv:2310.06825},
  year={2023}
}
```

## License

Apache 2.0 (original paper), MIT (this implementation)