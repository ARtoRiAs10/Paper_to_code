"""
Mixture-of-Depths: Dynamically Allocating Compute in Transformer-Based Language Models
Implementation based on: https://arxiv.org/abs/2404.02258

Key innovations:
- Learnable router decides which tokens skip each transformer block
- Each token is processed by either a full MoD block or skipped (residual pass-through)
- Static compute budget (capacity) per block
- ~50% compute reduction at same quality as standard transformer
- Works with top-k routing and auxiliary loss for load balancing
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MoDConfig:
    """Configuration for Mixture-of-Depths."""
    dim: int = 256
    n_layers: int = 4
    n_heads: int = 8
    vocab_size: int = 1000
    max_seq_len: int = 512
    dropout: float = 0.0
    
    # MoD specific
    capacity_factor: float = 0.5      # Fraction of tokens processed per block
    router_aux_loss_coef: float = 0.01 # Load balancing loss coefficient
    no_aux_loss: bool = False          # Disable aux loss
    
    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads


# ============================================================
# RMSNorm
# ============================================================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


# ============================================================
# MoD Router
# ============================================================

class MoDRouter(nn.Module):
    """
    Router for Mixture-of-Depths.
    
    Scores each token with a linear projection, then selects top-k tokens
    based on the capacity factor.
    """
    
    def __init__(self, dim: int, capacity_factor: float = 0.5):
        super().__init__()
        self.dim = dim
        self.capacity_factor = capacity_factor
        self.gate = nn.Linear(dim, 1, bias=False)
    
    def forward(
        self,
        x: torch.Tensor,          # (B, L, D)
        aux_loss: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Route tokens: select which tokens go through the block.

        Args:
            x: (B, L, D)
            aux_loss: whether to compute auxiliary load balancing loss
        Returns:
            token_mask: (B, L) boolean mask of selected tokens
            router_logits: (B, L) router scores
            aux_loss: scalar load balancing loss (or None)
        """
        B, L, D = x.shape

        # Router logits: (B, L, 1) -> (B, L)
        router_logits = self.gate(x).squeeze(-1)

        # Determine k (top-k tokens per sequence)
        k = max(1, int(L * self.capacity_factor))

        # Select top-k tokens per batch element
        topk_logits, topk_indices = torch.topk(router_logits, k, dim=-1)

        # Create boolean mask
        token_mask = torch.zeros(B, L, dtype=torch.bool, device=x.device)
        token_mask.scatter_(1, topk_indices, True)

        # Compute auxiliary loss (load balancing): encourage uniform expert use.
        loss = None
        if aux_loss:
            # Fraction of probability mass assigned to selected tokens per batch
            probs = torch.sigmoid(router_logits)
            selected_prob = (probs * token_mask.float()).sum(dim=-1) / k
            loss = ((selected_prob - 0.5) ** 2).mean()

        return token_mask, router_logits, loss


# ============================================================
# Standard Transformer Block
# ============================================================

class TransformerBlock(nn.Module):
    """Standard transformer block (used for MoD compute)."""
    
    def __init__(self, config: MoDConfig):
        super().__init__()
        self.config = config
        
        self.attention_norm = RMSNorm(config.dim)
        self.ffn_norm = RMSNorm(config.dim)
        
        self.attention = nn.MultiheadAttention(
            config.dim, config.n_heads, dropout=config.dropout, batch_first=True
        )
        
        self.ffn = nn.Sequential(
            nn.Linear(config.dim, config.dim * 4),
            nn.SiLU(),
            nn.Linear(config.dim * 4, config.dim),
        )
    
    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Pre-norm attention
        h = self.attention_norm(x)
        attn_out, _ = self.attention(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + attn_out
        
        # Pre-norm FFN
        h = self.ffn_norm(x)
        x = x + self.ffn(h)
        return x


# ============================================================
# MoD Block
# ============================================================

class MoDBlock(nn.Module):
    """
    Mixture-of-Depths block.
    
    Each token is either processed by a full transformer block (selected)
    or passed through with residual connection only (skipped).
    """
    
    def __init__(self, config: MoDConfig):
        super().__init__()
        self.config = config
        self.block = TransformerBlock(config)
        self.router = MoDRouter(config.dim, config.capacity_factor)
        self.router_aux_loss_coef = config.router_aux_loss_coef
    
    def forward(
        self,
        x: torch.Tensor,          # (B, L, D)
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Mixture-of-Depths forward pass.
        
        Args:
            x: (B, L, D)
            attn_mask: optional attention mask
        Returns:
            out: (B, L, D)
            aux_loss: router auxiliary loss
        """
        B, L, D = x.shape
        
        # Route: select top-k tokens
        token_mask, router_logits, aux_loss = self.router(x, aux_loss=self.training)
        
        # Process only selected tokens through the transformer block
        # For simplicity, we run the block on all tokens then mask
        # (In practice, you'd gather selected tokens, run block, scatter back)
        block_out = self.block(x, attn_mask=attn_mask)
        
        # Apply mask: selected tokens get block output, skipped tokens stay as x
        mask = token_mask.unsqueeze(-1).float()  # (B, L, 1)
        out = x + (block_out - x) * mask
        
        # Scale auxiliary loss
        if aux_loss is not None:
            aux_loss = aux_loss * self.router_aux_loss_coef
        
        return out, aux_loss


# ============================================================
# MoD Model
# ============================================================

class MoDModel(nn.Module):
    """Mixture-of-Depths language model."""
    
    def __init__(self, config: MoDConfig):
        super().__init__()
        self.config = config
        
        self.embedding = nn.Embedding(config.vocab_size, config.dim)
        self.pos_embedding = nn.Embedding(config.max_seq_len, config.dim)
        
        self.layers = nn.ModuleList([
            MoDBlock(config) for _ in range(config.n_layers)
        ])
        
        self.norm = RMSNorm(config.dim)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        
        # Tie weights
        self.lm_head.weight = self.embedding.weight
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(
        self,
        input_ids: torch.Tensor,      # (B, L)
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        B, L = input_ids.shape
        
        # Embeddings
        x = self.embedding(input_ids)
        if L <= self.config.max_seq_len:
            positions = torch.arange(L, device=input_ids.device)
            x = x + self.pos_embedding(positions).unsqueeze(0)
        
        # Causal mask
        causal_mask = torch.triu(torch.ones(L, L, device=input_ids.device, dtype=torch.bool), diagonal=1)
        
        # MoD blocks
        total_aux_loss = None
        for layer in self.layers:
            x, aux_loss = layer(x, attn_mask=causal_mask)
            if aux_loss is not None:
                if total_aux_loss is None:
                    total_aux_loss = aux_loss
                else:
                    total_aux_loss = total_aux_loss + aux_loss
        
        x = self.norm(x)
        logits = self.lm_head(x)
        
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )
            if total_aux_loss is not None:
                loss = loss + total_aux_loss
        
        return logits, loss, total_aux_loss
    
    def get_active_params_per_block(self) -> float:
        """Return fraction of params used per block (capacity_factor)."""
        return self.config.capacity_factor
    
    def get_num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ============================================================
# Example Usage
# ============================================================

if __name__ == "__main__":
    print("Testing Mixture-of-Depths implementation...")
    
    config = MoDConfig(
        dim=128, n_layers=2, n_heads=4, vocab_size=1000, max_seq_len=64,
        capacity_factor=0.5
    )
    model = MoDModel(config)
    print(f"Model params: {model.get_num_params():,}")
    
    x = torch.randint(0, 1000, (2, 32))
    logits, loss, aux_loss = model(x, targets=x)
    print(f"Logits: {logits.shape}, Loss: {loss.item():.4f}, Aux: {aux_loss.item():.6f}")
    
    # Verify router selects correct fraction
    router = MoDRouter(128, capacity_factor=0.5)
    test_x = torch.randn(2, 32, 128)
    mask, logits, _ = router(test_x, aux_loss=False)
    selected_frac = mask.float().mean().item()
    print(f"Selected fraction: {selected_frac:.2f} (target: 0.50)")
    assert abs(selected_frac - 0.5) < 0.1
    
    # Test training step
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    optimizer.zero_grad()
    logits, loss, aux_loss = model(x, targets=x)
    loss.backward()
    optimizer.step()
    print("Training step OK!")
    
    print("\nAll tests passed!")