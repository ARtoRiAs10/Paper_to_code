import torch.nn as nn
from positional_encoding import PositionalEncoding

class Embeddings(nn.Module):
    def __init__(self, vocab_size, d_model, max_seq_len=512, dropout=0.1):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_seq_len)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.pos_enc(self.token_emb(x)))