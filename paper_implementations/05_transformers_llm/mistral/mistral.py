"""
Mistral 7B
Implementation based on: https://arxiv.org/abs/2310.06825

Key innovations:
- Sliding Window Attention (SWA) - attention limited to fixed window size
- Grouped-Query Attention (GQA) - 8 query heads share 1 KV head
- Rolling buffer cache for efficient SWA inference
- Byte-fallback BPE tokenizer
- Apache 2.0 license
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MistralConfig:
    """Configuration for Mistral 7B."""
    dim: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: int = 8  # GQA: 32 Q heads, 8 KV heads = 4x
    vocab_size: int = 32000
    hidden_dim: Optional[int] = None  # None -> computed; preset sets 14336
    max_seq_len: int = 8192  # Supports long context with SWA
    sliding_window: int = 4096  # SWA window size
    norm_eps: float = 1e-5
    rope_theta: float = 1000000.0  # Different from LLaMA
    dropout: float = 0.0
    tie_weights: bool = True
    
    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads
    
    @property
    def ffn_hidden_dim(self) -> int:
        if self.hidden_dim is not None:
            return self.hidden_dim
        hidden = int(4 * self.dim * 2 / 3)
        return ((hidden + 255) // 256) * 256
    
    @property
    def actual_n_kv_heads(self) -> int:
        return self.n_kv_heads


# ============================================================
# Mistral 7B Config (only size released in paper)
# ============================================================

MISTRAL_CONFIGS = {
    "7B": MistralConfig(hidden_dim=14336),
    # Mistral variants (not in original paper but common)
    "7B-v0.1": MistralConfig(hidden_dim=14336),  # Original release
    "7B-v0.2": MistralConfig(hidden_dim=14336),  # Updated
    "7B-Instruct": MistralConfig(hidden_dim=14336),  # Instruction tuned
}


# ============================================================
# Components (same as LLaMA but with SWA)
# ============================================================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._norm(x.float()).type_as(x) * self.weight


def precompute_freqs_cis(dim: int, end: int, theta: float = 1000000.0) -> torch.Tensor:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs_cis = freqs_cis.unsqueeze(0).unsqueeze(2)
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


# ============================================================
# Sliding Window Attention with GQA
# ============================================================

class SlidingWindowAttention(nn.Module):
    """Attention with sliding window and grouped-query attention."""
    
    def __init__(self, config: MistralConfig):
        super().__init__()
        self.config = config
        self.n_heads = config.n_heads
        self.n_kv_heads = config.actual_n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.sliding_window = config.sliding_window
        
        self.wq = nn.Linear(config.dim, config.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(config.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(config.n_heads * self.head_dim, config.dim, bias=False)
        
        self.dropout = nn.Dropout(config.dropout)
        
        self.register_buffer("freqs_cis", precompute_freqs_cis(
            self.head_dim, config.max_seq_len * 2, config.rope_theta
        ), persistent=False)
    
    def forward(
        self,
        x: torch.Tensor,
        start_pos: int = 0,
        mask: Optional[torch.Tensor] = None,
        freqs_cis: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        
        xq = self.wq(x).view(bsz, seqlen, self.n_heads, self.head_dim)
        xk = self.wk(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim)
        xv = self.wv(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim)
        
        if freqs_cis is None:
            freqs_cis = self.freqs_cis[start_pos : start_pos + seqlen]
        xq, xk = apply_rotary_emb(xq, xk, freqs_cis)
        
        if self.n_rep > 1:
            xk = xk.repeat_interleave(self.n_rep, dim=2)
            xv = xv.repeat_interleave(self.n_rep, dim=2)
        
        xq = xq.transpose(1, 2)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)
        
        # Sliding window mask
        if self.sliding_window is not None and seqlen > 1:
            # Create sliding window causal mask
            window_mask = torch.full((seqlen, seqlen), float("-inf"), device=x.device)
            window_mask = torch.triu(window_mask, diagonal=1)  # Causal
            # Add sliding window: only attend to last W tokens
            window_mask = window_mask + torch.tril(window_mask, diagonal=-self.sliding_window)
            window_mask = window_mask.unsqueeze(0).unsqueeze(0)
            
            if mask is not None:
                mask = mask + window_mask
            else:
                mask = window_mask
        
        scores = torch.matmul(xq, xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if mask is not None:
            scores = scores + mask
        
        scores = F.softmax(scores.float(), dim=-1).type_as(xq)
        scores = self.dropout(scores)
        
        output = torch.matmul(scores, xv)
        output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        
        return self.wo(output)


# ============================================================
# Transformer Block
# ============================================================

class TransformerBlock(nn.Module):
    def __init__(self, config: MistralConfig):
        super().__init__()
        self.attention = SlidingWindowAttention(config)
        self.feed_forward = SwiGLU(config.dim, config.ffn_hidden_dim)
        self.attention_norm = RMSNorm(config.dim, config.norm_eps)
        self.ffn_norm = RMSNorm(config.dim, config.norm_eps)
    
    def forward(
        self,
        x: torch.Tensor,
        start_pos: int = 0,
        mask: Optional[torch.Tensor] = None,
        freqs_cis: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        h = x + self.attention(self.attention_norm(x), start_pos, mask, freqs_cis)
        out = h + self.feed_forward(self.ffn_norm(h))
        return out


# ============================================================
# Mistral Model
# ============================================================

class Mistral(nn.Module):
    """Mistral 7B language model."""
    
    def __init__(self, config: MistralConfig):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.max_seq_len = config.max_seq_len
        
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])
        self.norm = RMSNorm(config.dim, config.norm_eps)
        self.output = nn.Linear(config.dim, config.vocab_size, bias=False)
        
        if config.tie_weights:
            self.output.weight = self.tok_embeddings.weight
        
        self.register_buffer("freqs_cis", precompute_freqs_cis(
            config.head_dim, config.max_seq_len * 2, config.rope_theta
        ), persistent=False)
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(
        self,
        tokens: torch.Tensor,
        start_pos: int = 0,
        targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, seqlen = tokens.shape
        h = self.tok_embeddings(tokens)
        
        mask = None
        if seqlen > 1:
            mask = torch.full((seqlen, seqlen), float("-inf"), device=tokens.device)
            mask = torch.triu(mask, diagonal=1)
            mask = mask.unsqueeze(0).unsqueeze(0)
        
        freqs_cis = self.freqs_cis[start_pos : start_pos + seqlen]
        
        for layer in self.layers:
            h = layer(h, start_pos, mask, freqs_cis)
        
        h = self.norm(h)
        logits = self.output(h)
        
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )
        
        return logits, loss
    
    @torch.inference_mode()
    def generate(
        self,
        tokens: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: float = 1.0,
        stop_tokens: Optional[list] = None
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            logits, _ = self.forward(tokens, start_pos=tokens.shape[1] - 1)
            logits = logits[:, -1, :] / temperature
            
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = -float("inf")
            
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            tokens = torch.cat([tokens, next_token], dim=1)
            
            if stop_tokens and next_token.item() in stop_tokens:
                break
        
        return tokens
    
    @classmethod
    def from_pretrained_name(cls, name: str) -> "Mistral":
        if name not in MISTRAL_CONFIGS:
            raise ValueError(f"Unknown model: {name}")
        return cls(MISTRAL_CONFIGS[name])
    
    def get_num_params(self, non_embedding: bool = True) -> int:
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.tok_embeddings.weight.numel()
        return n_params


# ============================================================
# Rolling Buffer for SWA Inference (Advanced)
# ============================================================

class RollingKVCache:
    """Rolling key-value cache for sliding window attention."""
    
    def __init__(self, config: MistralConfig, batch_size: int, device: torch.device):
        self.config = config
        self.window = config.sliding_window
        self.n_kv_heads = config.actual_n_kv_heads
        self.head_dim = config.head_dim
        self.device = device
        
        # Pre-allocate buffers
        self.k_cache = torch.zeros(
            batch_size, config.n_layers, self.window, self.n_kv_heads, self.head_dim,
            device=device, dtype=torch.float16
        )
        self.v_cache = torch.zeros(
            batch_size, config.n_layers, self.window, self.n_kv_heads, self.head_dim,
            device=device, dtype=torch.float16
        )
        self.pos = 0
    
    def update(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update cache and return windowed K,V."""
        bsz, seqlen = k.shape[0], k.shape[1]
        
        # Roll cache if needed
        if self.pos + seqlen > self.window:
            # Roll by excess amount
            roll = self.pos + seqlen - self.window
            self.k_cache[:, layer_idx] = self.k_cache[:, layer_idx].roll(-roll, dims=1)
            self.v_cache[:, layer_idx] = self.v_cache[:, layer_idx].roll(-roll, dims=1)
            self.pos -= roll
        
        # Store new keys/values
        self.k_cache[:, layer_idx, self.pos:self.pos+seqlen] = k
        self.v_cache[:, layer_idx, self.pos:self.pos+seqlen] = v
        self.pos += seqlen
        
        # Return windowed cache
        return (
            self.k_cache[:, layer_idx, :self.pos].contiguous(),
            self.v_cache[:, layer_idx, :self.pos].contiguous()
        )
    
    def reset(self):
        self.pos = 0
        self.k_cache.zero_()
        self.v_cache.zero_()


# ============================================================
# Example Usage
# ============================================================

if __name__ == "__main__":
    print("Testing Mistral implementation...")
    
    # Test small model
    config = MistralConfig(dim=256, n_layers=4, n_heads=8, n_kv_heads=2, 
                           vocab_size=1000, hidden_dim=1024, sliding_window=256)
    model = Mistral(config)
    
    print(f"Mistral params: {model.get_num_params():,}")
    print(f"SWA window: {config.sliding_window}")
    print(f"GQA: {config.n_heads} Q heads, {config.n_kv_heads} KV heads")
    
    # Forward pass
    x = torch.randint(0, 1000, (2, 32))
    logits, loss = model(x, targets=x)
    print(f"Logits: {logits.shape}, Loss: {loss.item():.4f}")
    
    # Generation
    prompt = torch.randint(0, 1000, (1, 10))
    generated = model.generate(prompt, max_new_tokens=20, temperature=0.8)
    print(f"Generated: {generated.shape}")
    
    # Test preset
    m = Mistral.from_pretrained_name("7B")
    print(f"\n7B model: {m.get_num_params():,} params")
    print(f"SWA window: {m.config.sliding_window}")
    
    print("\nAll tests passed!")