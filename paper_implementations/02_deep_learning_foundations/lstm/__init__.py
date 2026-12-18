"""
LSTM — Long Short-Term Memory (1997)

Reference: "Long Short-Term Memory" (Hochreiter & Schmidhuber, 1997)
DOI: 10.1162/neco.1997.9.8.1735
"""

from .config import Config, get_config, CONFIGS
from .model import LSTM, LSTMCell, LSTM_Standard, LSTM_Bidirectional, LSTM_Deep, build_model

__version__ = "0.1.0"
__all__ = [
    "Config", "get_config", "CONFIGS",
    "LSTM", "LSTMCell", "LSTM_Standard", "LSTM_Bidirectional", "LSTM_Deep",
    "build_model",
]

PAPER_METADATA = {
    "title": "Long Short-Term Memory",
    "authors": ["Sepp Hochreiter", "Jürgen Schmidhuber"],
    "year": 1997,
    "venue": "Neural Computation",
    "arxiv": "",
    "doi": "10.1162/neco.1997.9.8.1735",
    "pivotal_shift": "Introduced gated memory cells enabling learning of long-range dependencies in sequences",
    "keywords": ["rnn", "lstm", "gated-recurrent", "long-range-dependencies", "sequences"],
}