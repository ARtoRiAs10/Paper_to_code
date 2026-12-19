"""
FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning
Implementation based on: https://arxiv.org/abs/2307.08691

Key innovations:
- IO-aware attention: minimizes HBM reads/writes via tiling
- Online softmax: computes softmax incrementally without full materialization
- Better parallelism: parallelizes over batch and heads
- ~2x speedup over FlashAttention-1, ~10x over standard attention
- Exact attention (not approximate)
"""
from __future__ import annotations
import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Online Softmax
# ============================================================

class OnlineSoftmax:
    """
    Online softmax for tiled attention computation.
    
    Maintains running max (m) and running sum (l) across tiles,
    allowing exact softmax computation in a single pass.
    """
    
    def __init__(self, initial_value: float = -float("inf")):
        self.m = None           # Running max
        self.l = 0.0            # Running sum of exp(x - m)
    
    def update(self, values: torch.Tensor) -> torch.Tensor:
        """
        Update running softmax with new values.
        
        Args:
            values: (..., tile_size) new attention scores
        Returns:
            Scaling factors for previous values
        """
        tile_max = values.max(dim=-1, keepdim=True).values
        if self.m is None:
            self.m = tile_max
            self.l = torch.exp(values - self.m).sum(dim=-1, keepdim=True)
            scale = torch.ones_like(tile_max)
        else:
            new_m = torch.maximum(self.m, tile_max)
            scale = torch.exp(self.m - new_m)
            self.l = self.l * scale + torch.exp(values - new_m).sum(dim=-1, keepdim=True)
            self.m = new_m
        return scale


# ============================================================
# FlashAttention-2 Core (Tiled + Online Softmax)
# ============================================================

def flash_attention_2(
    query: torch.Tensor,    # (B, H, L, D)
    key: torch.Tensor,      # (B, H, S, D)
    value: torch.Tensor,    # (B, H, S, D)
    causal: bool = True,
    scale: Optional[float] = None,
    block_size_q: int = 64,
    block_size_k: int = 64,
    dropout: float = 0.0,
    training: bool = False,
) -> torch.Tensor:
    """
    FlashAttention-2 forward pass (PyTorch implementation of the tiling algorithm).
    
    The key insight: instead of materializing the full (L x S) attention matrix,
    we process Q in tiles (block_size_q) and K/V in tiles (block_size_k),
    maintaining running softmax statistics (m, l, O).
    
    This reduces memory from O(L²) to O(L * block_size).
    
    Args:
        query: (B, H, L, D)
        key: (B, H, S, D)
        value: (B, H, S, D)
        causal: whether to apply causal mask
        scale: scale factor (default: 1/sqrt(D))
        block_size_q: Q tile size
        block_size_k: K/V tile size
        dropout: attention dropout rate
        training: whether in training mode
    Returns:
        output: (B, H, L, D)
    """
    B, H, L, D = query.shape
    S = key.shape[2]
    
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    
    # Output accumulator
    output = torch.zeros_like(query)
    
    # Process in Q blocks
    for i in range(0, L, block_size_q):
        q_block = query[:, :, i:i+block_size_q, :]  # (B, H, Bq, D)
        Bq = q_block.shape[2]
        
        # Running softmax stats for this Q block
        m = torch.full((B, H, Bq, 1), -float("inf"), device=query.device, dtype=query.dtype)
        l = torch.zeros((B, H, Bq, 1), device=query.device, dtype=query.dtype)
        O = torch.zeros((B, H, Bq, D), device=query.device, dtype=query.dtype)
        
        # Process in K/V blocks
        for j in range(0, S, block_size_k):
            k_block = key[:, :, j:j+block_size_k, :]
            v_block = value[:, :, j:j+block_size_k, :]
            Bk = k_block.shape[2]
            
            # Compute attention scores for this tile
            # S_ij = Q_i @ K_j^T / sqrt(D)
            scores = torch.matmul(q_block, k_block.transpose(-2, -1)) * scale  # (B, H, Bq, Bk)
            
            # Apply causal mask if needed
            if causal:
                # Mask positions where q_pos < k_pos
                q_pos = torch.arange(i, i + Bq, device=query.device).unsqueeze(1)
                k_pos = torch.arange(j, j + Bk, device=query.device).unsqueeze(0)
                mask = q_pos >= k_pos
                scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), -float("inf"))
            
            # Online softmax update
            tile_max = scores.max(dim=-1, keepdim=True).values
            new_m = torch.maximum(m, tile_max)
            
            # Rescale factors
            exp_diff = torch.exp(m - new_m)  # Rescale previous O and l
            exp_scores = torch.exp(scores - new_m)  # (B, H, Bq, Bk)
            
            # Update statistics
            l = l * exp_diff + exp_scores.sum(dim=-1, keepdim=True)
            m = new_m
            
            # Update output: O = O * exp(m_old - m_new) + exp(scores - m_new) @ V
            O = O * exp_diff + torch.matmul(exp_scores, v_block)
        
        # Normalize output
        O = O / l
        
        # Store in output tensor
        output[:, :, i:i+block_size_q, :] = O
    
    return output


# ============================================================
# FlashAttention-2 Module
# ============================================================

class FlashAttention2(nn.Module):
    """
    Multi-head attention using FlashAttention-2 algorithm.
    """
    
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        block_size_q: int = 64,
        block_size_k: int = 64,
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.block_size_q = block_size_q
        self.block_size_k = block_size_k
        
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.wo = nn.Linear(d_model, d_model)
    
    def forward(
        self,
        query: torch.Tensor,    # (B, L, D)
        key: torch.Tensor,      # (B, S, D)
        value: torch.Tensor,    # (B, S, D)
        causal: bool = True,
    ) -> torch.Tensor:
        B, L, _ = query.shape
        S = key.shape[1]
        
        # Project to Q, K, V
        Q = self.wq(query).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.wk(key).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.wv(value).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        
        # FlashAttention
        out = flash_attention_2(
            Q, K, V,
            causal=causal,
            block_size_q=self.block_size_q,
            block_size_k=self.block_size_k,
            dropout=self.dropout,
            training=self.training,
        )
        
        # Combine heads and project
        out = out.transpose(1, 2).contiguous().view(B, L, self.d_model)
        return self.wo(out)


# ============================================================
# Verification Utilities
# ============================================================

def verify_flash_attention(
    B: int = 2,
    H: int = 4,
    L: int = 128,
    D: int = 64,
    causal: bool = True,
    block_size_q: int = 32,
    block_size_k: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Verify FlashAttention-2 against standard attention.
    
    Returns:
        flash_out: FlashAttention output
        ref_out: Standard attention output
        max_diff: Maximum absolute difference
    """
    torch.manual_seed(42)
    Q = torch.randn(B, H, L, D)
    K = torch.randn(B, H, L, D)
    V = torch.randn(B, H, L, D)
    
    scale = 1.0 / math.sqrt(D)
    
    # Standard attention
    scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
    if causal:
        mask = torch.tril(torch.ones(L, L, dtype=torch.bool))
        scores = scores.masked_fill(~mask, -float("inf"))
    attn_weights = F.softmax(scores, dim=-1)
    ref_out = torch.matmul(attn_weights, V)
    
    # FlashAttention-2
    flash_out = flash_attention_2(
        Q, K, V, causal=causal, scale=scale,
        block_size_q=block_size_q, block_size_k=block_size_k
    )
    
    max_diff = (flash_out - ref_out).abs().max().item()
    return flash_out, ref_out, max_diff


# ============================================================
# Example Usage
# ============================================================

if __name__ == "__main__":
    print("Testing FlashAttention-2 implementation...")
    
    # Verify correctness against standard attention
    flash_out, ref_out, max_diff = verify_flash_attention(
        B=2, H=4, L=128, D=64, causal=True, block_size_q=32, block_size_k=32
    )
    print(f"Correctness check - Max diff: {max_diff:.6f}")
    assert max_diff < 1e-5, f"Too large discrepancy: {max_diff}"
    print("✅ FlashAttention-2 matches standard attention!")
    
    # Test module
    attn = FlashAttention2(d_model=256, n_heads=8, dropout=0.0)
    q = torch.randn(2, 64, 256)
    k = torch.randn(2, 64, 256)
    v = torch.randn(2, 64, 256)
    out = attn(q, k, v, causal=True)
    print(f"Module output shape: {out.shape}")
    
    # Test causal vs non-causal
    out_nc = attn(q, k, v, causal=False)
    print(f"Non-causal output shape: {out_nc.shape}")
    
    # Test different block sizes
    for bq, bk in [(16, 16), (32, 32), (64, 64), (32, 64)]:
        _, _, diff = verify_flash_attention(
            B=2, H=4, L=128, D=64, causal=True, block_size_q=bq, block_size_k=bk
        )
        print(f"Block sizes ({bq}, {bk}) - Max diff: {diff:.6f}")
    
    print("\nAll tests passed!")