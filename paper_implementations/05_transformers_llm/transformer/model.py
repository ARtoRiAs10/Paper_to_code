"""
Transformer — Attention Is All You Need (2017)

Reference: "Attention Is All You Need" (Vaswani et al., 2017)
arXiv: 1706.03762

Paper section mapping:
- Section 3.1: Encoder-Decoder Architecture -> Transformer class
- Section 3.2: Attention -> MultiHeadAttention, scaled_dot_product_attention
- Section 3.3: Position-wise FFN -> PositionWiseFFN
- Section 3.4: Embeddings & Positional Encoding -> Embeddings, PositionalEncoding
- Section 3.5: Regularization -> Dropout in residual connections
"""

from __future__ import annotations
import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

# Handle both package import and direct file import
try:
    from .config import Config, get_config
except ImportError:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from config import Config, get_config


# ============================================================
# Attention
# ============================================================

def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout: Optional[nn.Dropout] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Scaled Dot-Product Attention.

    Paper section: 3.2.1
    Equation: Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
    """
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)

    attn_weights = F.softmax(scores, dim=-1)

    if dropout is not None:
        attn_weights = dropout(attn_weights)

    output = torch.matmul(attn_weights, value)
    return output, attn_weights


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention.

    Paper section: 3.2.2
    Allows model to jointly attend to information from different representation subspaces.
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Linear projections
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Split into (batch, num_heads, seq_len, d_k)"""
        return x.view(x.size(0), -1, self.num_heads, self.d_k).transpose(1, 2)

    def combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Combine heads back to (batch, seq_len, d_model)"""
        return x.transpose(1, 2).contiguous().view(x.size(0), -1, self.d_model)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = query.size(0)

        # Linear projections
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        # Split heads
        Q = self.split_heads(Q)
        K = self.split_heads(K)
        V = self.split_heads(V)

        # Attention
        attn_output, attn_weights = scaled_dot_product_attention(
            Q, K, V, mask=mask, dropout=self.dropout
        )

        # Combine heads and project
        output = self.W_o(self.combine_heads(attn_output))
        return output, attn_weights


# ============================================================
# Feed-Forward Network
# ============================================================

class PositionWiseFFN(nn.Module):
    """
    Position-wise Feed-Forward Network.

    Paper section: 3.3
    FFN(x) = max(0, xW_1 + b_1)W_2 + b_2
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


# ============================================================
# Embeddings & Positional Encoding
# ============================================================

class Embeddings(nn.Module):
    """
    Token embeddings with scaling by sqrt(d_model).

    Paper section: 3.4
    """

    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embedding(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding.

    Paper section: 3.5
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model: int, max_seq_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_seq_len, d_model)

        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to embeddings."""
        x = x + self.pe[:, :x.size(1), :].to(x.device)
        return self.dropout(x)


# ============================================================
# Encoder / Decoder Layers
# ============================================================

class EncoderLayer(nn.Module):
    """
    Single Encoder Layer.

    Paper section: 3.1 (Encoder)
    Structure: MultiHeadAttention -> Add&Norm -> FFN -> Add&Norm
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = PositionWiseFFN(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Self-attention
        attn_output, _ = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))

        # Feed-forward
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        return x


class DecoderLayer(nn.Module):
    """
    Single Decoder Layer.

    Paper section: 3.1 (Decoder)
    Structure: Masked MultiHeadAttention -> Add&Norm ->
               Cross-Attention -> Add&Norm ->
               FFN -> Add&Norm
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = PositionWiseFFN(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        enc_output: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Masked self-attention
        attn_output, _ = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))

        # Cross-attention
        attn_output, _ = self.cross_attn(x, enc_output, enc_output, src_mask)
        x = self.norm2(x + self.dropout(attn_output))

        # Feed-forward
        ffn_output = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_output))
        return x


# ============================================================
# Encoder / Decoder Stacks
# ============================================================

class Encoder(nn.Module):
    """Encoder stack."""

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        vocab_size: int = 10000,
        max_seq_len: int = 5000
    ):
        super().__init__()
        self.embeddings = Embeddings(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.embeddings(x)
        x = self.pos_encoding(x)
        for layer in self.layers:
            x = layer(x, mask)
        return x


class Decoder(nn.Module):
    """Decoder stack."""

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        vocab_size: int = 10000,
        max_seq_len: int = 5000
    ):
        super().__init__()
        self.embeddings = Embeddings(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        enc_output: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = self.embeddings(x)
        x = self.pos_encoding(x)
        for layer in self.layers:
            x = layer(x, enc_output, src_mask, tgt_mask)
        return x


# ============================================================
# Full Transformer Model
# ============================================================

class Transformer(nn.Module):
    """
    Full Transformer model (Encoder-Decoder).

    Paper section: 3.1
    Architecture: Encoder -> Decoder -> Linear -> Softmax
    """

    def __init__(self, config: Config):
        super().__init__()
        self.config = config

        # Model hyperparameters from config
        d_model = config.model_kwargs.get("d_model", 512)
        num_layers = config.model_kwargs.get("num_layers", 6)
        num_heads = config.model_kwargs.get("num_heads", 8)
        d_ff = config.model_kwargs.get("d_ff", 2048)
        dropout = config.model_kwargs.get("dropout", 0.1)
        src_vocab_size = config.src_vocab_size
        tgt_vocab_size = config.tgt_vocab_size
        max_seq_len = config.max_seq_len

        self.encoder = Encoder(
            num_layers, d_model, num_heads, d_ff, dropout,
            src_vocab_size, max_seq_len
        )
        self.decoder = Decoder(
            num_layers, d_model, num_heads, d_ff, dropout,
            tgt_vocab_size, max_seq_len
        )
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        """Initialize weights following paper (Xavier uniform)."""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def make_src_mask(self, src: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
        """Create padding mask for source."""
        # (batch, 1, 1, src_len)
        return (src != pad_idx).unsqueeze(1).unsqueeze(2)

    def make_tgt_mask(self, tgt: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
        """Create causal + padding mask for target."""
        batch_size, tgt_len = tgt.shape
        # Padding mask
        pad_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)  # (batch, 1, 1, tgt_len)
        # Causal mask
        causal_mask = torch.tril(torch.ones(tgt_len, tgt_len, device=tgt.device)).bool()
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, tgt_len, tgt_len)
        # Combine
        return pad_mask & causal_mask

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            src: (batch, src_seq_len)
            tgt: (batch, tgt_seq_len)
            src_mask: optional mask for encoder
            tgt_mask: optional mask for decoder
        Returns:
            logits: (batch, tgt_seq_len, tgt_vocab_size)
        """
        if src_mask is None:
            src_mask = self.make_src_mask(src)
        if tgt_mask is None:
            tgt_mask = self.make_tgt_mask(tgt)

        enc_output = self.encoder(src, src_mask)
        dec_output = self.decoder(tgt, enc_output, src_mask, tgt_mask)
        logits = self.fc_out(dec_output)
        return logits

    def encode(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Encode source sequence."""
        if src_mask is None:
            src_mask = self.make_src_mask(src)
        return self.encoder(src, src_mask)

    def decode(
        self,
        tgt: torch.Tensor,
        enc_output: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Decode target sequence given encoder output."""
        if tgt_mask is None:
            tgt_mask = self.make_tgt_mask(tgt)
        return self.decoder(tgt, enc_output, src_mask, tgt_mask)

    def get_num_params(self, non_embedding: bool = True) -> int:
        """Return number of parameters."""
        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if non_embedding:
            n_params -= self.encoder.embeddings.embedding.weight.numel()
            n_params -= self.decoder.embeddings.embedding.weight.numel()
        return n_params

    @classmethod
    def from_pretrained(cls, checkpoint_path: str, config: Config = None, strict: bool = True) -> "Transformer":
        if config is None:
            config = get_config("smoke")
        model = cls(config)
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=strict)
        return model


# ============================================================
# Loss Function
# ============================================================

def transformer_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pad_idx: int = 0,
    label_smoothing: float = 0.0
) -> torch.Tensor:
    """
    Cross-entropy loss with label smoothing.

    Paper section: 7 (Training)
    """
    if label_smoothing > 0:
        return F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
            ignore_index=pad_idx,
            label_smoothing=label_smoothing
        )
    return F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        targets.view(-1),
        ignore_index=pad_idx
    )


# ============================================================
# Factory functions
# ============================================================

def Transformer_Base(config: Config = None, **kwargs) -> Transformer:
    """Transformer Base (512 d_model, 6 layers, 8 heads)"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({
        "d_model": 512, "num_layers": 6, "num_heads": 8, "d_ff": 2048, **kwargs
    })
    return Transformer(config)


def Transformer_Big(config: Config = None, **kwargs) -> Transformer:
    """Transformer Big (1024 d_model, 6 layers, 16 heads)"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({
        "d_model": 1024, "num_layers": 6, "num_heads": 16, "d_ff": 4096, **kwargs
    })
    return Transformer(config)


def build_model(config: Config = None) -> Transformer:
    """Factory function."""
    if config is None:
        config = get_config("smoke")
    return Transformer(config)


# ============================================================
# Example usage / smoke test
# ============================================================

if __name__ == "__main__":
    cfg = get_config("smoke")
    model = build_model(cfg)
    print(f"Model: Transformer")
    print(f"Params: {model.get_num_params():,}")

    # Test forward pass
    src = torch.randint(0, cfg.src_vocab_size, (cfg.batch_size, cfg.max_seq_len))
    tgt = torch.randint(0, cfg.tgt_vocab_size, (cfg.batch_size, cfg.max_seq_len))

    logits = model(src, tgt)
    print(f"Source shape: {src.shape}")
    print(f"Target shape: {tgt.shape}")
    print(f"Logits shape: {logits.shape}")
    print("✅ Smoke forward pass OK")