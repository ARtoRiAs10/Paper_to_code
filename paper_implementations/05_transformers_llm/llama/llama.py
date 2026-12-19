"""
LLaMA: Open and Efficient Foundation Language Models
Implementation based on: https://arxiv.org/abs/2302.13971

Key architectural differences from standard Transformer:
- Pre-normalization (RMSNorm instead of LayerNorm)
- SwiGLU activation instead of ReLU/GELU
- Rotary Positional Embeddings (RoPE) instead of absolute positions
- No bias terms in linear layers
- Grouped-query attention (in later variants)
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Optional, Tuple, List
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LLaMAConfig:
    """Configuration for LLaMA models."""
    # Model sizes from paper: 7B, 13B, 33B, 65B
    dim: int = 4096              # Hidden dimension
    n_layers: int = 32           # Number of transformer layers
    n_heads: int = 32            # Number of attention heads
    n_kv_heads: Optional[int] = None  # For grouped-query attention (None = standard MHA)
    vocab_size: int = 32000      # Vocabulary size (SentencePiece tokenizer)
    hidden_dim: Optional[int] = None  # FFN hidden dim (usually 4*dim * 2/3 for SwiGLU)
    max_seq_len: int = 2048      # Maximum sequence length
    norm_eps: float = 1e-5       # RMSNorm epsilon
    rope_theta: float = 10000.0  # RoPE base frequency
    dropout: float = 0.0         # Dropout (not used in original LLaMA)
    tie_weights: bool = True     # Tie input/output embeddings
    
    # Computed properties
    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads
    
    @property
    def ffn_hidden_dim(self) -> int:
        if self.hidden_dim is not None:
            return self.hidden_dim
        # SwiGLU: 2/3 * 4 * dim, rounded to multiple of 256
        hidden = int(4 * self.dim * 2 / 3)
        return ((hidden + 255) // 256) * 256
    
    @property
    def actual_n_kv_heads(self) -> int:
        return self.n_kv_heads if self.n_kv_heads is not None else self.n_heads


# ============================================================
# Model Presets from Paper
# ============================================================

LLAMA_CONFIGS = {
    "7B": LLaMAConfig(dim=4096, n_layers=32, n_heads=32, vocab_size=32000),
    "13B": LLaMAConfig(dim=5120, n_layers=40, n_heads=40, vocab_size=32000),
    "33B": LLaMAConfig(dim=6656, n_layers=60, n_heads=52, vocab_size=32000),
    "65B": LLaMAConfig(dim=8192, n_layers=80, n_heads=64, vocab_size=32000),
}


# ============================================================
# RMSNorm (Pre-normalization)
# ============================================================

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (no bias, no mean centering)."""
    
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._norm(x.float()).type_as(x) * self.weight


# ============================================================
# Rotary Positional Embeddings (RoPE)
# ============================================================

def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0) -> torch.Tensor:
    """Precompute complex exponential frequencies for RoPE."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary embeddings to query and key tensors."""
    # xq, xk: (batch, seq_len, n_heads, head_dim)
    # freqs_cis: (seq_len, head_dim/2) complex
    
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    
    freqs_cis = freqs_cis.unsqueeze(0).unsqueeze(2)  # (1, seq_len, 1, head_dim/2)
    
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    
    return xq_out.type_as(xq), xk_out.type_as(xk)


# ============================================================
# SwiGLU Feed-Forward Network
# ============================================================

class SwiGLU(nn.Module):
    """SwiGLU activation: Swish(x) * x = x * sigmoid(x) * x"""
    
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)  # Gate
        self.w2 = nn.Linear(dim, hidden_dim, bias=False)  # Up projection
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)  # Down projection
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU: w3(SiLU(w1(x)) * w2(x))
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


# ============================================================
# Attention with RoPE and Optional Grouped-Query
# ============================================================

class Attention(nn.Module):
    """Multi-head attention with RoPE and optional grouped-query attention."""
    
    def __init__(self, config: LLaMAConfig):
        super().__init__()
        self.config = config
        self.n_heads = config.n_heads
        self.n_kv_heads = config.actual_n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        
        # Projections (no bias)
        self.wq = nn.Linear(config.dim, config.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(config.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(config.n_heads * self.head_dim, config.dim, bias=False)
        
        self.dropout = nn.Dropout(config.dropout)
        
        # Cache for RoPE frequencies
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
        
        # Project to q, k, v
        xq = self.wq(x).view(bsz, seqlen, self.n_heads, self.head_dim)
        xk = self.wk(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim)
        xv = self.wv(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim)
        
        # Apply RoPE
        if freqs_cis is None:
            freqs_cis = self.freqs_cis[start_pos : start_pos + seqlen]
        xq, xk = apply_rotary_emb(xq, xk, freqs_cis)
        
        # Grouped-query attention: repeat k, v for n_rep heads
        if self.n_rep > 1:
            xk = xk.repeat_interleave(self.n_rep, dim=2)
            xv = xv.repeat_interleave(self.n_rep, dim=2)
        
        # Attention: (bsz, n_heads, seqlen, head_dim)
        xq = xq.transpose(1, 2)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(xq, xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if mask is not None:
            scores = scores + mask
        
        scores = F.softmax(scores.float(), dim=-1).type_as(xq)
        scores = self.dropout(scores)
        
        output = torch.matmul(scores, xv)  # (bsz, n_heads, seqlen, head_dim)
        output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        
        return self.wo(output)


# ============================================================
# Transformer Block
# ============================================================

class TransformerBlock(nn.Module):
    """LLaMA transformer block with pre-normalization."""
    
    def __init__(self, config: LLaMAConfig):
        super().__init__()
        self.attention = Attention(config)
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
        # Pre-normalization attention
        h = x + self.attention(self.attention_norm(x), start_pos, mask, freqs_cis)
        # Pre-normalization FFN
        out = h + self.feed_forward(self.ffn_norm(h))
        return out


# ============================================================
# LLaMA Model
# ============================================================

class LLaMA(nn.Module):
    """LLaMA language model."""
    
    def __init__(self, config: LLaMAConfig):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.max_seq_len = config.max_seq_len
        
        # Token embeddings
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.dim)
        
        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])
        
        # Output norm and head
        self.norm = RMSNorm(config.dim, config.norm_eps)
        self.output = nn.Linear(config.dim, config.vocab_size, bias=False)
        
        # Tie weights
        if config.tie_weights:
            self.output.weight = self.tok_embeddings.weight
        
        # Precompute RoPE frequencies
        self.register_buffer("freqs_cis", precompute_freqs_cis(
            config.head_dim, config.max_seq_len * 2, config.rope_theta
        ), persistent=False)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module: nn.Module):
        """Initialize weights following LLaMA paper."""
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
        """
        Args:
            tokens: (batch, seq_len) token indices
            start_pos: Starting position for RoPE (for kv-cache inference)
            targets: (batch, seq_len) target tokens for loss computation
        Returns:
            logits: (batch, seq_len, vocab_size)
            loss: Cross-entropy loss if targets provided
        """
        bsz, seqlen = tokens.shape
        h = self.tok_embeddings(tokens)
        
        # Causal mask
        mask = None
        if seqlen > 1:
            mask = torch.full((seqlen, seqlen), float("-inf"), device=tokens.device)
            mask = torch.triu(mask, diagonal=1)
            mask = mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seqlen, seqlen)
        
        # Get RoPE frequencies
        freqs_cis = self.freqs_cis[start_pos : start_pos + seqlen]
        
        # Forward through layers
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
        stop_tokens: Optional[List[int]] = None
    ) -> torch.Tensor:
        """Generate tokens autoregressively."""
        for _ in range(max_new_tokens):
            logits, _ = self.forward(tokens, start_pos=tokens.shape[1] - 1)
            logits = logits[:, -1, :] / temperature
            
            # Top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            
            # Top-p (nucleus) filtering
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
    def from_pretrained_name(cls, name: str) -> "LLaMA":
        """Create model from preset name (7B, 13B, 33B, 65B)."""
        if name not in LLAMA_CONFIGS:
            raise ValueError(f"Unknown model size: {name}. Choose from {list(LLAMA_CONFIGS.keys())}")
        return cls(LLAMA_CONFIGS[name])
    
    def get_num_params(self, non_embedding: bool = True) -> int:
        """Return number of parameters."""
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.tok_embeddings.weight.numel()
        return n_params


# ============================================================
# Loss Function
# ============================================================

def llama_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Cross-entropy loss for LLaMA."""
    return F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        targets.view(-1),
        ignore_index=-1
    )


# ============================================================
# Example Usage
# ============================================================

if __name__ == "__main__":
    # Test model creation and forward pass
    print("Testing LLaMA implementation...")
    
    # Create small model for testing
    config = LLaMAConfig(
        dim=256,
        n_layers=4,
        n_heads=8,
        vocab_size=1000,
        max_seq_len=128
    )
    model = LLaMA(config)
    
    print(f"Model params: {model.get_num_params():,}")
    print(f"Config: {config}")
    
    # Test forward pass
    x = torch.randint(0, 1000, (2, 32))
    logits, loss = model(x, targets=x)
    print(f"Logits shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")
    
    # Test generation
    prompt = torch.randint(0, 1000, (1, 10))
    generated = model.generate(prompt, max_new_tokens=20, temperature=0.8)
    print(f"Generated shape: {generated.shape}")
    
    print("\nAll tests passed!")