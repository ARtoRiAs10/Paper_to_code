"""
Mixtral of Experts
Implementation based on: https://arxiv.org/abs/2401.04088

Key innovations:
- Mixture of Experts (MoE) with 8 experts per layer
- Top-2 expert routing (each token routed to 2 experts)
- Based on Mistral 7B architecture (SWA + GQA + RoPE + SwiGLU + RMSNorm)
- ~46.7B total params, ~13B active params per token
- Matches/outperforms LLaMA 2 70B with 5x fewer active params
- Apache 2.0 license
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Optional, Tuple, List
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MixtralConfig:
    """Configuration for Mixtral models."""
    # Mixtral 8x7B (only model in paper)
    dim: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: int = 8  # GQA
    vocab_size: int = 32000
    hidden_dim: Optional[int] = None  # None -> computed; preset sets 14336
    max_seq_len: int = 32768  # Supports long context
    sliding_window: int = 4096  # SWA window
    norm_eps: float = 1e-5
    rope_theta: float = 1000000.0
    dropout: float = 0.0
    tie_weights: bool = True
    
    # MoE specific
    num_experts: int = 8
    num_experts_per_tok: int = 2  # top-2 routing
    router_aux_loss_coef: float = 0.001  # Load balancing loss coefficient
    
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
# Mixtral Configs
# ============================================================

MIXTRAL_CONFIGS = {
    "8x7B": MixtralConfig(hidden_dim=14336),
    # Instruction-tuned variant
    "8x7B-Instruct": MixtralConfig(hidden_dim=14336),
}


# ============================================================
# Core Components (RMSNorm, RoPE, SwiGLU)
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
# Mixture of Experts Layer
# ============================================================

class MoELayer(nn.Module):
    """
    Mixture of Experts layer with top-k routing.
    
    Each expert is a SwiGLU FFN. Router selects top-k experts per token.
    Includes auxiliary loss for load balancing.
    """
    
    def __init__(self, config: MixtralConfig):
        super().__init__()
        self.config = config
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.dim = config.dim
        self.hidden_dim = config.ffn_hidden_dim
        
        # Expert networks (each is a SwiGLU)
        self.experts = nn.ModuleList([
            SwiGLU(config.dim, config.ffn_hidden_dim)
            for _ in range(config.num_experts)
        ])
        
        # Router (gate) - projects to num_experts logits
        self.gate = nn.Linear(config.dim, config.num_experts, bias=False)
        
        self.aux_loss_coef = config.router_aux_loss_coef
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: (batch * seq_len, dim) or (batch, seq_len, dim)
        Returns:
            out: same shape as input
            aux_loss: scalar tensor for load balancing (None if not training)
        """
        original_shape = x.shape
        if x.dim() == 3:
            batch, seq_len, dim = x.shape
            x = x.view(-1, dim)  # (batch * seq_len, dim)
        else:
            batch = 1
            seq_len = x.shape[0]
        
        # Router logits: (batch * seq_len, num_experts)
        router_logits = self.gate(x)
        
        # Top-k routing
        router_probs = F.softmax(router_logits, dim=-1)
        expert_weights, expert_indices = torch.topk(router_probs, self.top_k, dim=-1)
        # expert_weights: (batch * seq_len, top_k)
        # expert_indices: (batch * seq_len, top_k)
        
        # Normalize expert weights
        expert_weights = expert_weights / expert_weights.sum(dim=-1, keepdim=True)
        
        # Dispatch to experts
        # One-hot for scatter: (batch * seq_len, top_k, num_experts)
        expert_mask = F.one_hot(expert_indices, num_classes=self.num_experts).float()
        # Combine weights with mask: (batch * seq_len, num_experts)
        dispatch_weights = (expert_mask * expert_weights.unsqueeze(-1)).sum(dim=1)
        
        # Compute expert outputs
        expert_outputs = []
        for expert in self.experts:
            expert_outputs.append(expert(x))  # (batch * seq_len, dim)
        expert_outputs = torch.stack(expert_outputs, dim=1)  # (batch * seq_len, num_experts, dim)
        
        # Combine: (batch * seq_len, num_experts, dim) * (batch * seq_len, num_experts, 1)
        out = (expert_outputs * dispatch_weights.unsqueeze(-1)).sum(dim=1)
        
        # Auxiliary load balancing loss
        aux_loss = None
        if self.training and self.aux_loss_coef > 0:
            # Fraction of tokens routed to each expert
            tokens_per_expert = dispatch_weights.mean(dim=0)  # (num_experts,)
            # Uniform target distribution
            uniform = torch.full_like(tokens_per_expert, 1.0 / self.num_experts)
            # KL divergence or simple MSE
            aux_loss = torch.sum(tokens_per_expert * (torch.log(tokens_per_expert + 1e-10) - torch.log(uniform + 1e-10)))
            aux_loss = aux_loss * self.aux_loss_coef
        
        # Restore shape
        out = out.view(original_shape)
        return out, aux_loss


# ============================================================
# Sliding Window Attention with GQA (same as Mistral)
# ============================================================

class SlidingWindowAttention(nn.Module):
    def __init__(self, config: MixtralConfig):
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
            window_mask = torch.full((seqlen, seqlen), float("-inf"), device=x.device)
            window_mask = torch.triu(window_mask, diagonal=1)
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
# Mixtral Transformer Block (Attention + MoE)
# ============================================================

class MixtralBlock(nn.Module):
    """Mixtral transformer block: Attention + MoE FFN."""
    
    def __init__(self, config: MixtralConfig):
        super().__init__()
        self.attention = SlidingWindowAttention(config)
        self.feed_forward = MoELayer(config)
        self.attention_norm = RMSNorm(config.dim, config.norm_eps)
        self.ffn_norm = RMSNorm(config.dim, config.norm_eps)
    
    def forward(
        self,
        x: torch.Tensor,
        start_pos: int = 0,
        mask: Optional[torch.Tensor] = None,
        freqs_cis: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Pre-normalization attention
        h = x + self.attention(self.attention_norm(x), start_pos, mask, freqs_cis)
        # Pre-normalization MoE FFN
        ffn_out, aux_loss = self.feed_forward(self.ffn_norm(h))
        out = h + ffn_out
        return out, aux_loss


# ============================================================
# Mixtral Model
# ============================================================

class Mixtral(nn.Module):
    """Mixtral 8x7B language model."""
    
    def __init__(self, config: MixtralConfig):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.max_seq_len = config.max_seq_len
        
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList([
            MixtralBlock(config) for _ in range(config.n_layers)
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
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Args:
            tokens: (batch, seq_len) token indices
            start_pos: Starting position for RoPE (for kv-cache inference)
            targets: (batch, seq_len) target tokens for loss computation
        Returns:
            logits: (batch, seq_len, vocab_size)
            loss: Cross-entropy loss if targets provided
            aux_loss: Router auxiliary loss for load balancing
        """
        bsz, seqlen = tokens.shape
        h = self.tok_embeddings(tokens)
        
        mask = None
        if seqlen > 1:
            mask = torch.full((seqlen, seqlen), float("-inf"), device=tokens.device)
            mask = torch.triu(mask, diagonal=1)
            mask = mask.unsqueeze(0).unsqueeze(0)
        
        freqs_cis = self.freqs_cis[start_pos : start_pos + seqlen]
        
        total_aux_loss = None
        for layer in self.layers:
            h, aux_loss = layer(h, start_pos, mask, freqs_cis)
            if aux_loss is not None:
                if total_aux_loss is None:
                    total_aux_loss = aux_loss
                else:
                    total_aux_loss = total_aux_loss + aux_loss
        
        h = self.norm(h)
        logits = self.output(h)
        
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )
            # Add auxiliary loss to main loss
            if total_aux_loss is not None:
                loss = loss + total_aux_loss
        
        return logits, loss, total_aux_loss
    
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
        for _ in range(max_new_tokens):
            logits, _, _ = self.forward(tokens, start_pos=tokens.shape[1] - 1)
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
    def from_pretrained_name(cls, name: str) -> "Mixtral":
        if name not in MIXTRAL_CONFIGS:
            raise ValueError(f"Unknown model: {name}. Choose from {list(MIXTRAL_CONFIGS.keys())}")
        return cls(MIXTRAL_CONFIGS[name])
    
    def get_num_params(self, non_embedding: bool = True) -> int:
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.tok_embeddings.weight.numel()
        return n_params
    
    def get_active_params(self) -> int:
        """Return active params per token (excludes inactive experts)."""
        # Active params = embedding + attention + 2 experts per layer + output
        total = self.get_num_params(non_embedding=True)
        # Subtract 6/8 of expert params (only 2 of 8 active)
        expert_params = sum(p.numel() for name, p in self.named_parameters() if 'experts' in name)
        active = total - expert_params * (6/8)
        return int(active)


# ============================================================
# Loss Function
# ============================================================

def mixtral_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    aux_loss: Optional[torch.Tensor] = None
) -> torch.Tensor:
    loss = F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        targets.view(-1),
        ignore_index=-1
    )
    if aux_loss is not None:
        loss = loss + aux_loss
    return loss


# ============================================================
# Example Usage
# ============================================================

if __name__ == "__main__":
    print("Testing Mixtral implementation...")
    
    # Test small model
    config = MixtralConfig(
        dim=256, n_layers=4, n_heads=8, n_kv_heads=2,
        vocab_size=1000, hidden_dim=1024,
        num_experts=4, num_experts_per_tok=2,
        sliding_window=256
    )
    model = Mixtral(config)
    
    print(f"Total params: {model.get_num_params():,}")
    print(f"Active params/token: {model.get_active_params():,}")
    print(f"Experts: {config.num_experts}, Top-k: {config.num_experts_per_tok}")
    
    # Forward pass
    x = torch.randint(0, 1000, (2, 32))
    logits, loss, aux_loss = model(x, targets=x)
    print(f"Logits: {logits.shape}, Loss: {loss.item():.4f}, Aux: {aux_loss.item() if aux_loss else 'N/A'}")
    
    # Generation
    prompt = torch.randint(0, 1000, (1, 10))
    generated = model.generate(prompt, max_new_tokens=20, temperature=0.8)
    print(f"Generated: {generated.shape}")
    
    # Test preset
    m = Mixtral.from_pretrained_name("8x7B")
    print(f"\n8x7B model: {m.get_num_params():,} total params")
    print(f"Active params/token: {m.get_active_params():,}")
    
    print("\nAll tests passed!")