# BitNet: Scaling 1-bit Transformers for Large Language Models

Implementation of **BitNet** (arXiv:2310.11453) and **BitNet b1.58** (arXiv:2402.17764).

## Key ideas
- **BitLinear** replaces `nn.Linear`: weights quantized to 1-bit `{-1, 1}` or
  ternary `{-1, 0, 1}` (1.58-bit).
- Activations are quantized to 8-bit per token (absmax scaling).
- RMSNorm before quantization removes outlier scale issues.
- At scale matches FP16 transformers with 8–9× lower memory.

## Equations
- 1-bit: `W_q = sign(W)`
- 1.58-bit: `W_q = clip(W / absmean(W), -1, 1).round()`
- Forward: `y = (|W|_mean) * (x_q @ W_q^T)` with per-token activation scale.

## Usage
```python
import torch
from bitnet import BitNet, BitNetConfig

cfg = BitNetConfig(dim=128, n_layers=2, n_heads=4, vocab_size=1000, bits=1.58)
model = BitNet(cfg)
x = torch.randint(0, 1000, (2, 32))
logits, loss = model(x, targets=x)
```

## Tests
```bash
pytest test_bitnet.py -v
```
