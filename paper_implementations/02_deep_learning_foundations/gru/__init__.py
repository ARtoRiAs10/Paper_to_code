"""
GRU — Gated Recurrent Unit (2014)

Reference: "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation"
arXiv: 1406.1078
"""

from .config import Config, get_config, CONFIGS
from .model import GRU, GRUCell, GRU_Standard, GRU_Bidirectional, GRU_Deep, build_model

__version__ = "0.1.0"
__all__ = [
    "Config", "get_config", "CONFIGS",
    "GRU", "GRUCell", "GRU_Standard", "GRU_Bidirectional", "GRU_Deep",
    "build_model",
]

PAPER_METADATA = {
    "title": "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation",
    "authors": ["Kyunghyun Cho", "Bart van Merriënboer", "Caglar Gulcehre", "Dzmitry Bahdanau", "Fethi Bougares", "Holger Schwenk", "Yoshua Bengio"],
    "year": 2014,
    "venue": "EMNLP",
    "arxiv": "1406.1078",
    "pivotal_shift": "Introduced GRU - simplified gated recurrent unit with fewer parameters than LSTM but comparable performance",
    "keywords": ["rnn", "gru", "gated-recurrent", "encoder-decoder", "translation"],
}