# Transformer — Attention Is All You Need

**Paper:** [Attention Is All You Need](https://arxiv.org/abs/1706.03762)  
**Authors:** Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin  
**Venue:** NeurIPS 2017  
**arXiv:** [1706.03762](https://arxiv.org/abs/1706.03762)

---

## Pivotal Shift

> Replaced recurrence with self-attention; enabled parallelization and became foundation for modern LLMs

The Transformer architecture replaced RNNs/LSTMs with pure self-attention mechanisms, enabling:
- **Full parallelization** during training (no sequential dependencies)
- **Long-range dependencies** via direct attention paths
- **Scalability** to massive models (BERT, GPT, T5, LLaMA, etc.)

---

## Implementation Status

| Component | Status | Notes |
|-----------|--------|-------|
| Multi-Head Attention | ✅ Complete | Scaled dot-product + masking |
| Position-wise FFN | ✅ Complete | ReLU activation |
| Sinusoidal Positional Encoding | ✅ Complete | Fixed, non-learned |
| Encoder Stack | ✅ Complete | 6 layers (configurable) |
| Decoder Stack | ✅ Complete | Masked self-attn + cross-attn |
| Label Smoothing | ✅ Complete | 0.1 as in paper |
| Learning Rate Schedule | ✅ Complete | Warmup + inverse sqrt decay |
| Beam Search / Greedy Decoding | ✅ Complete | Inference utilities |
| Training Loop | ✅ Complete | With synthetic data |
| Tests | ✅ Complete | Shapes, gradients, determinism, overfit |

---

## Quick Start

### Installation

```bash
# From repo root
pip install -e ".[torch]"
```

### Smoke Test (CPU, < 1 min)

```bash
cd paper_implementations/05_transformers_llm/transformer
python -m pytest test_model.py -v
# Or run directly:
python test_model.py
```

### Training

```bash
# Minimal smoke training
python train.py --config smoke

# Development config (GPU recommended)
python train.py --config dev --wandb

# Full paper config (requires multi-GPU)
python train.py --config paper --wandb
```

### Evaluation

```bash
python eval.py --checkpoint checkpoints/smoke/best.pt --config smoke
```

### Inference / Demo

```bash
# Single sequence
python inference.py --checkpoint checkpoints/smoke/best.pt --config smoke --src "hello world"

# Interactive mode
python inference.py --checkpoint checkpoints/smoke/best.pt --config smoke --interactive

# Beam search
python inference.py --checkpoint checkpoints/smoke/best.pt --config smoke --src "hello world" --beam 4
```

---

## Architecture Details

### Model Variants (from paper)

| Variant | d_model | Layers | Heads | d_ff | Params |
|---------|---------|--------|-------|------|--------|
| Base | 512 | 6 | 8 | 2048 | ~65M |
| Big | 1024 | 6 | 16 | 4096 | ~213M |

### Key Components

```
Transformer
├── Encoder
│   ├── Embeddings (×√d_model)
│   ├── PositionalEncoding (sinusoidal)
│   └── N × EncoderLayer
│       ├── MultiHeadAttention
│       ├── Add & LayerNorm
│       ├── PositionWiseFFN
│       └── Add & LayerNorm
├── Decoder
│   ├── Embeddings (×√d_model)
│   ├── PositionalEncoding (sinusoidal)
│   └── N × DecoderLayer
│       ├── Masked MultiHeadAttention
│       ├── Add & LayerNorm
│       ├── Cross-Attention (Enc-Dec)
│       ├── Add & LayerNorm
│       ├── PositionWiseFFN
│       └── Add & LayerNorm
└── Linear (d_model → tgt_vocab)
```

### Attention Mechanism

**Scaled Dot-Product Attention:**
```
Attention(Q, K, V) = softmax(QK^T / √d_k) V
```

**Multi-Head Attention:**
```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
where head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
```

---

## Configurations

| Config | Device | Batch | Epochs | Seq Len | d_model | Layers | Use Case |
|--------|--------|-------|--------|---------|---------|--------|----------|
| `smoke` | CPU | 16 | 1 | 64 | 128 | 2 | CI/testing |
| `dev` | GPU | 32 | 10 | 128 | 256 | 4 | Development |
| `base` | GPU | 64 | 20 | 256 | 512 | 6 | Paper Base |
| `big` | GPU | 32 | 20 | 512 | 1024 | 6 | Paper Big |
| `paper` | GPU | 4096* | 12 | 512 | 512 | 6 | Full reproduction |

*Tokens per batch (gradient accumulation)

---

## Paper Reproduction Notes

The original paper trained on WMT 2014 English-German (~4.5M sentence pairs) and English-French (~36M pairs).

**Hardware:** 8 × NVIDIA P100 GPUs  
**Training time:** 12 hours (Base), 3.5 days (Big)  
**BPE vocabulary:** 32K tokens  
**Label smoothing:** 0.1  
**Dropout:** 0.1 (Base), 0.3 (Big)  
**LR schedule:** Warmup 4000 steps, then inverse sqrt decay

### To reproduce:
1. Download WMT14 dataset
2. Apply BPE tokenization (32K merges)
3. Use `paper` config with 8 GPUs
4. Train for 100K steps (Base) / 300K steps (Big)

Current implementation uses synthetic data for smoke/dev tests. Replace `get_dataloaders()` in `train.py` with real dataset loading.

---

## Benchmark Results

Run benchmarks:
```bash
python benchmark.py
```

Expected results (approximate, on A100 40GB):

| Config | Params | Train tok/s | Inference ms | Peak Mem |
|--------|--------|-------------|--------------|----------|
| smoke | 0.5M | ~500K | ~2ms | ~500 MB |
| dev | 5M | ~200K | ~5ms | ~1.5 GB |
| base | 65M | ~50K | ~20ms | ~8 GB |
| big | 213M | ~15K | ~60ms | ~24 GB |

---

## Testing

```bash
# Run all tests
python -m pytest test_model.py -v

# Specific test classes
python -m pytest test_model.py::TestModelBasics -v
python -m pytest test_model.py::TestForwardPass -v
python -m pytest test_model.py::TestTrainingBasics -v
python -m pytest test_model.py::TestDeterminism -v
python -m pytest test_model.py::TestOverfitOneBatch -v
python -m pytest test_model.py::TestModelIO -v
python -m pytest test_model.py::TestMasks -v
```

### Test Coverage

- ✅ Model instantiation
- ✅ Parameter counting
- ✅ Forward pass shapes & dtypes
- ✅ NaN/Inf detection
- ✅ Backward pass gradients
- ✅ Optimizer step updates
- ✅ Deterministic forward
- ✅ Deterministic training step
- ✅ Overfit single batch (capacity test)
- ✅ Checkpoint save/load
- ✅ Source/target mask generation
- ✅ Causal masking correctness

---

## File Structure

```
transformer/
├── paper.yaml          # Paper metadata
├── config.py           # Config dataclasses (smoke, dev, paper, base, big)
├── model.py            # Core implementation
├── train.py            # Training loop
├── eval.py             # Evaluation script
├── inference.py        # Inference/generation demo
├── benchmark.py        # Performance benchmarking
├── test_model.py       # Unit tests
├── requirements.txt    # Dependencies
├── examples/           # Example scripts
│   └── basic_usage.py
└── tests/              # Additional test files
```

---

## Extending

### Add Real Dataset

Modify `get_dataloaders()` in `train.py`:

```python
def get_dataloaders(config: Config):
    from datasets import load_dataset
    from tokenizers import Tokenizer
    
    # Load WMT14
    dataset = load_dataset("wmt14", "de-en")
    
    # Tokenize with BPE
    tokenizer = Tokenizer.from_file("bpe_tokenizer.json")
    # ... preprocessing ...
    
    return train_loader, val_loader, test_loader
```

### Add New Variants

In `config.py`, add new config to `CONFIGS`:

```python
"custom": Config(
    name="custom",
    model_kwargs={
        "d_model": 768,
        "num_layers": 12,
        "num_heads": 12,
        "d_ff": 3072,
    },
),
```

Then use: `python train.py --config custom`

---

## References

- [Original Paper](https://arxiv.org/abs/1706.03762)
- [Tensor2Tensor Implementation](https://github.com/tensorflow/tensor2tensor)
- [Annotated Transformer](https://nlp.seas.harvard.edu/2018/04/03/attention.html)
- [PyTorch Official Tutorial](https://pytorch.org/tutorials/beginner/transformer_tutorial.html)

---

## License

MIT License - see LICENSE file in repo root.