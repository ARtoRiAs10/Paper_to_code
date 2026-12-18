"""
Transformer — Vaswani et al. (2017)

Reference: "Attention Is All You Need"
"""

from .transformer import Transformer
from .encoder import Encoder
from .decoder import Decoder
from .embeddings import Embeddings
from .attention import MultiHeadAttention
from .mask import create_padding_mask, create_look_ahead_mask

__version__ = "0.1.0"
__all__ = [
    "Transformer",
    "Encoder",
    "Decoder",
    "Embeddings",
    "MultiHeadAttention",
    "create_padding_mask",
    "create_look_ahead_mask",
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