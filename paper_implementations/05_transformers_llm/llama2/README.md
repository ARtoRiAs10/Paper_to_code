# LLaMA 2: Open Foundation and Fine-Tuned Chat Models

## Paper Information
- **Title:** LLaMA 2: Open Foundation and Fine-Tuned Chat Models
- **Authors:** Touvron et al. (Meta AI)
- **Year:** 2023
- **arXiv:** [2307.09288](https://arxiv.org/abs/2307.09288)
- **Implementation:** PyTorch

## Key Improvements over LLaMA 1

1. **Grouped-Query Attention (GQA)** - Reduces KV cache memory for faster inference
2. **40% More Training Data** - 2T tokens vs 1.4T tokens
3. **Doubled Context Length** - 4096 vs 2048
4. **RLHF for Chat Models** - LLaMA-2-Chat with safety alignment
5. **Commercial License** - Permissive for commercial use

## Model Sizes

| Model | Dim | Layers | Heads | KV Heads | GQA Factor | Params | Tokens |
|-------|-----|--------|-------|----------|------------|--------|--------|
| 7B | 4096 | 32 | 32 | 4 | 8x | 6.7B | 2T |
| 13B | 5120 | 40 | 40 | 8 | 5x | 13B | 2T |
| 70B | 8192 | 80 | 64 | 8 | 8x | 70B | 2T |

## Grouped-Query Attention (GQA)

GQA shares key/value heads across multiple query heads:
- **Standard MHA:** Each query head has its own K,V head
- **MQA:** All query heads share single K,V head (extreme)
- **GQA:** Middle ground - groups of query heads share K,V heads

```
7B:  32 Q heads, 4 KV heads  -> 8 Q heads share 1 KV head
13B: 40 Q heads, 8 KV heads  -> 5 Q heads share 1 KV head
70B: 64 Q heads, 8 KV heads  -> 8 Q heads share 1 KV head
```

Benefits: Faster inference, smaller KV cache, minimal quality loss.

## Architecture (Same as LLaMA 1 + GQA)

- RMSNorm pre-normalization
- SwiGLU feed-forward
- Rotary Positional Embeddings (RoPE)
- No bias in linear layers
- Tied embeddings

## Chat Template (LLaMA-2-Chat)

```
<<SYS>>
{{ system_prompt }}
<</SYS>>

{{ user_message }} [/INST]
```

## Usage

```python
from llama2 import LLaMA2, LLaMA2Config, format_llama2_chat

# From preset
model = LLaMA2.from_pretrained_name("7B")

# Custom config with GQA
config = LLaMA2Config(dim=512, n_layers=8, n_heads=8, n_kv_heads=2, vocab_size=32000)
model = LLaMA2(config)

# Forward
logits, loss = model(tokens, targets=tokens)

# Generate
generated = model.generate(prompt, max_new_tokens=100, temperature=0.8)

# Chat formatting
prompt = format_llama2_chat("You are helpful.", "Hello!")
```

## Files

| File | Description |
|------|-------------|
| `paper.yaml` | Paper metadata |
| `llama2.py` | Full implementation with GQA |
| `test_llama2.py` | Unit tests (pytest) |
| `examples/basic_usage.py` | Usage examples |

## Running Tests

```bash
cd paper_implementations/05_transformers_llm/llama2
pytest test_llama2.py -v
```

## Running Examples

```bash
cd paper_implementations/05_transformers_llm/llama2
python examples/basic_usage.py
```

## Training Recipe (from paper)

- **Pretraining:** 2T tokens, AdamW, cosine decay, 4M batch size
- **Context:** 4096 (doubled from LLaMA 1)
- **RLHF:** SFT + RM + PPO for chat models
- **Safety:** Red-teaming, refusal training

## Citation

```bibtex
@article{touvron2023llama2,
  title={LLaMA 2: Open Foundation and Fine-Tuned Chat Models},
  author={Touvron, Hugo and Martin, Louis and Stone, Kevin and Albert, Peter and Almahairi, Amjad and Babaei, Yasmine and Bashlykov, Nikolay and Batra, Soumya and Bhargava, Prajjwal and Bhosale, Shruti and others},
  journal={arXiv preprint arXiv:2307.09288},
  year={2023}
}
```