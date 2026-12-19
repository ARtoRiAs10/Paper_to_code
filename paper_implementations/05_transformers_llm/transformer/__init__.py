"""
Transformer — Vaswani et al. (2017)

Reference: "Attention Is All You Need"
"""

from .model import (
    Transformer,
    Encoder,
    Decoder,
    Embeddings,
    MultiHeadAttention,
    PositionWiseFFN,
    EncoderLayer,
    DecoderLayer,
    PositionalEncoding,
    scaled_dot_product_attention,
    transformer_loss,
    Transformer_Base,
    Transformer_Big,
    build_model,
)

__version__ = "0.1.0"
__all__ = [
    "Transformer",
    "Encoder",
    "Decoder",
    "Embeddings",
    "MultiHeadAttention",
    "PositionWiseFFN",
    "EncoderLayer",
    "DecoderLayer",
    "PositionalEncoding",
    "scaled_dot_product_attention",
    "transformer_loss",
    "Transformer_Base",
    "Transformer_Big",
    "build_model",
]

PAPER_METADATA = {
    "title": "Attention Is All You Need",
    "authors": ["Ashish Vaswani", "Noam Shazeer", "Niki Parmar", "Jakob Uszkoreit", "Llion Jones", "Aidan N. Gomez", "Lukasz Kaiser", "Illia Polosukhin"],
    "year": 2017,
    "venue": "NeurIPS",
    "arxiv": "1706.03762",
    "pivotal_shift": "Replaced recurrence with self-attention; enabled parallelization and became foundation for modern LLMs",
    "keywords": ["transformer", "attention", "self-attention", "sequence-modeling", "nlp", "mt"],
}