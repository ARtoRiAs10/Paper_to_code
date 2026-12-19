# LLaMA: Open and Efficient Foundation Language Models

## Paper Information
- **Title:** LLaMA: Open and Efficient Foundation Language Models
- **Authors:** Touvron et al. (Meta AI)
- **Year:** 2023
- **arXiv:** [2302.13971](https://arxiv.org/abs/2302.13971)
- **Implementation:** PyTorch

## Key Innovations

1. **Pre-normalization with RMSNorm** - Replaces LayerNorm, no bias, no mean centering
2. **SwiGLU Activation** - Replaces ReLU/GELU with Swish-gated linear unit
3. **Rotary Positional Embeddings (RoPE)** - Relative position encoding via complex rotation
3. **No Bias Terms** - All linear layers omit bias parameters
4. **Training Optimization** - Smaller models trained on more tokens (Chinchilla scaling)

## Model Sizes (from paper)

| Model | Dim | Layers | Heads | Params | Tokens |
|-------|-----|--------|-------|--------|--------|
| 7B | 4096 | 32 | 32 | 6.7B | 1T |
| 13B | 5120 | 40 | 40 | 13B | 1T |
| 33B | 6656 | 60 | 52 | 33B | 1.4T |
| 65B | 8192 | 80 | 64 | 65B | 1.4T |

## Architecture Details

### RMSNorm
```python
# No mean centering, no bias
x_norm = x / sqrt(mean(x^2) + eps) * weight
```

### SwiGLU
```python
# Gated linear unit with SiLU
output = w3(SiLU(w1(x)) * w2(x))
```

### RoPE
```python
# Complex rotation in query/key space
q_rot = q * exp(i * theta * position)
k_rot = k * exp(i * theta * position)
```

## Usage

```python
from llama import LLaMA, LLaMAConfig

# From preset
model = LLaMA.from_pretrained_name("7B")

# Custom config
config = LLaMAConfig(dim=512, n_layers=8, n_heads=8, vocab_size=32000)
model = LLaMA(config)

# Forward
logits, loss = model(tokens, targets=tokens)

# Generate
generated = model.generate(prompt, max_new_tokens=100, temperature=0.8)
```

## Files

| File | Description |
|------|-------------|
| `paper.yaml` | Paper metadata |
| `llama.py` | Full implementation |
| `test_llama.py` | Unit tests (pytest) |
| `examples/basic_usage.py` | Usage examples |

## Running Tests

```bash
cd paper_implementations/05_transformers_llm/llama
pytest test_llama.py -v
```

## Running Examples

```bash
cd paper_implementations/05_transformers_llm/llama
python examples/basic_usage.py
```

## Training Recipe (from paper)

- **Optimizer:** AdamW (β1=0.9, β2=0.95)
- **Learning Rate:** 3e-4 (7B), 1.5e-4 (65B) with cosine decay
- **Weight Decay:** 0.1
- **Batch Size:** 4M tokens
- **Sequence Length:** 2048
- **Warmup:** 2000 steps
- **Precision:** BF16

## Citation

```bibtex
@article{touvron2023llama,
  title={LLaMA: Open and Efficient Foundation Language Models},
  author={Touvron, Hugo and Lavril, Thibaut and Izacard, Gautier and Martinet, Xavier and Lachaux, Marie-Anne and Lacroix, Timoth\'ee and Rozi\`ere, Baptiste and Goyal, Naman and Hambro, Eric and Azhar, Faisal and others},
  journal={arXiv preprint arXiv:2302.13971},
  year={2023}
}
```