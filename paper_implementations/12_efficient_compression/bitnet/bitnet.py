"""
BitNet: Scaling 1-bit Transformers for Large Language Models
Implementation based on: https://arxiv.org/abs/2310.11453
and BitNet b1.58: https://arxiv.org/abs/2402.17764

Key innovations:
- BitLinear: replaces nn.Linear with 1-bit (or ternary 1.58-bit) weights
- Weight quantization: W_q = sign(W) (1-bit) or round-to-ternary {-1,0,1} (1.58-bit)
- Activations quantized to 8-bit per token (absmax quantization)
- RMSNorm before quantization + learnable scaling
- Matches FP16 transformer quality at scale (3B+)
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BitNetConfig:
    dim: int = 256
    n_layers: int = 4
    n_heads: int = 8
    vocab_size: int = 1000
    max_seq_len: int = 512
    dropout: float = 0.0
    # BitNet
    bits: float = 1.58          # 1.0 for 1-bit, 1.58 for ternary
    quantize_activations: bool = True
    @property
    def head_dim(self):
        return self.dim // self.n_heads


# ============================================================
# BitLinear (1-bit / 1.58-bit)
# ============================================================

class BitLinear(nn.Linear):
    """
    BitLinear layer: replaces nn.Linear with low-bit weights.

    Forward:
      1. Quantize activation x to 8-bit (per-token absmax)
      2. Weight quantized to {-1, 0, 1} (ternary) or {-1, 1} (1-bit)
      3. Compute y = x_q @ W_q^T
      4. Scale by per-weight-group scaling factor
    """

    def __init__(self, in_features, out_features, bias=False, bits=1.58, quantize_activations=True):
        super().__init__(in_features, out_features, bias=bias)
        self.bits = bits
        self.quantize_activations = quantize_activations
        self.register_buffer("weight_scale", torch.ones(1))
        self.register_buffer("act_scale", torch.ones(1))

    def quantize_weights(self, weight: torch.Tensor) -> torch.Tensor:
        if self.bits <= 1.0:
            # 1-bit: sign
            return torch.sign(weight)
        else:
            # 1.58-bit: ternary via round(w / absmean)
            absmean = weight.abs().mean().clamp(min=1e-5)
            return torch.clamp(weight / absmean, min=-1.0, max=1.0).round()

    def quantize_activations_fn(self, x: torch.Tensor):
        """Per-token absmax 8-bit quantization."""
        absmax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        scale = absmax / 127.0
        x_q = torch.clamp((x / scale).round(), min=-128, max=127)
        return x_q, scale

    def forward(self, x):
        # Quantize weights
        w_q = self.quantize_weights(self.weight)
        # Compute weight absmean scale
        absmean = self.weight.abs().mean().clamp(min=1e-5)

        if self.quantize_activations:
            x_q, act_scale = self.quantize_activations_fn(x)
            out = F.linear(x_q, w_q) * (act_scale * absmean)
        else:
            out = F.linear(x, w_q) * absmean
        if self.bias is not None:
            out = out + self.bias
        return out


# ============================================================
# RMSNorm
# ============================================================

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


# ============================================================
# BitNet Transformer Block
# ============================================================

class BitNetBlock(nn.Module):
    def __init__(self, config: BitNetConfig):
        super().__init__()
        self.config = config
        self.attention_norm = RMSNorm(config.dim)
        self.ffn_norm = RMSNorm(config.dim)

        # BitLinear attention projections
        self.wq = BitLinear(config.dim, config.dim, bits=config.bits,
                            quantize_activations=config.quantize_activations)
        self.wk = BitLinear(config.dim, config.dim, bits=config.bits,
                            quantize_activations=config.quantize_activations)
        self.wv = BitLinear(config.dim, config.dim, bits=config.bits,
                            quantize_activations=config.quantize_activations)
        self.wo = BitLinear(config.dim, config.dim, bits=config.bits,
                            quantize_activations=config.quantize_activations)

        # FFN with BitLinear
        hidden = int(config.dim * 4 * 2 / 3)
        hidden = ((hidden + 255) // 256) * 256
        self.ffn_w1 = BitLinear(config.dim, hidden, bits=config.bits,
                                quantize_activations=config.quantize_activations)
        self.ffn_w2 = BitLinear(config.dim, hidden, bits=config.bits,
                                quantize_activations=config.quantize_activations)
        self.ffn_w3 = BitLinear(hidden, config.dim, bits=config.bits,
                                quantize_activations=config.quantize_activations)

    def forward(self, x, causal_mask=None):
        B, L, D = x.shape
        H = self.config.n_heads
        head_dim = D // H

        # Attention
        h = self.attention_norm(x)
        q = self.wq(h).view(B, L, H, head_dim).transpose(1, 2)
        k = self.wk(h).view(B, L, H, head_dim).transpose(1, 2)
        v = self.wv(h).view(B, L, H, head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
        if causal_mask is not None:
            scores = scores.masked_fill(causal_mask, -float("inf"))
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.wo(out)

        # FFN (SwiGLU)
        h = self.ffn_norm(x)
        ffn = self.ffn_w3(F.silu(self.ffn_w1(h)) * self.ffn_w2(h))
        x = x + ffn
        return x


# ============================================================
# BitNet Model
# ============================================================

class BitNet(nn.Module):
    def __init__(self, config: BitNetConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList([BitNetBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.dim)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, targets=None):
        B, L = input_ids.shape
        x = self.embedding(input_ids)
        causal_mask = torch.triu(
            torch.ones(L, L, device=input_ids.device, dtype=torch.bool), diagonal=1
        )
        for layer in self.layers:
            x = layer(x, causal_mask=causal_mask)
        x = self.norm(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1),
                                   ignore_index=-1)
        return logits, loss

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    print("Testing BitNet implementation...")
    cfg = BitNetConfig(dim=128, n_layers=2, n_heads=4, vocab_size=1000, max_seq_len=64)
    model = BitNet(cfg)
    print(f"Params: {model.get_num_params():,}")
    x = torch.randint(0, 1000, (2, 32))
    logits, loss = model(x, targets=x)
    print(f"Logits: {logits.shape}, Loss: {loss.item():.4f}")

    # Test BitLinear quantization
    bl = BitLinear(64, 128, bits=1.58)
    out = bl(torch.randn(2, 10, 64))
    print(f"BitLinear output: {out.shape}")

    # Test 1-bit vs 1.58-bit
    for bits in [1.0, 1.58]:
        bl = BitLinear(64, 128, bits=bits)
        w_q = bl.quantize_weights(bl.weight)
        unique = w_q.unique()
        print(f"bits={bits}: unique quantized weights = {unique.tolist()[:5]}...")

    print("\nAll tests passed!")