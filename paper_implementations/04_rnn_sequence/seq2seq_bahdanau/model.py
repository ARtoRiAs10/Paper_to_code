"""Seq2Seq with Bahdanau additive attention (Sutskever et al. 2014; Bahdanau et al. 2015)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class Encoder(nn.Module):
    def __init__(self, vocab: int, emb_dim: int, hidden_dim: int, pad_idx: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(vocab, emb_dim, padding_idx=pad_idx)
        self.gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)

    def forward(self, src):
        emb = self.embedding(src)
        outputs, hidden = self.gru(emb)  # (B,S,H), (1,B,H)
        return outputs, hidden


class BahdanauAttention(nn.Module):
    """score(s_{t-1}, h_j) = v^T tanh(W1 s_{t-1} + W2 h_j)."""
    def __init__(self, hidden_dim: int, attn_dim: int):
        super().__init__()
        self.W1 = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.W2 = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, query, keys, mask=None):
        # query: (B,H) ; keys: (B,S,H) -> context (B,H), weights (B,S)
        energy = torch.tanh(self.W2(keys) + self.W1(query).unsqueeze(1))
        scores = self.v(energy).squeeze(-1)  # (B,S)
        if mask is not None:
            scores = scores.masked_fill(~mask.bool(), -1e9)
        weights = F.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), keys).squeeze(1)  # (B,H)
        return context, weights


class Decoder(nn.Module):
    def __init__(self, vocab: int, emb_dim: int, hidden_dim: int, attn_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab, emb_dim)
        self.attention = BahdanauAttention(hidden_dim, attn_dim)
        self.gru_cell = nn.GRUCell(emb_dim + hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim + hidden_dim + emb_dim, vocab)

    def forward(self, tgt_in, enc_outputs, hidden, src_mask=None):
        # tgt_in: (B,T) ; enc_outputs: (B,S,H) ; hidden: (B,H)
        emb = self.embedding(tgt_in)
        B, T, _ = emb.shape
        outputs = []
        weights = []
        h = hidden
        for t in range(T):
            context, w = self.attention(h, enc_outputs, src_mask)
            weights.append(w)
            x = torch.cat([emb[:, t], context], dim=-1)
            h = self.gru_cell(x, h)
            out = self.out(torch.cat([h, context, emb[:, t]], dim=-1))
            outputs.append(out)
        return torch.stack(outputs, dim=1), h, torch.stack(weights, dim=1)


class Seq2Seq(nn.Module):
    def __init__(self, vocab: int = 20, emb_dim: int = 16, hidden_dim: int = 32,
                 attn_dim: int = 32, pad_idx: int = 0):
        super().__init__()
        self.pad_idx = pad_idx
        self.encoder = Encoder(vocab, emb_dim, hidden_dim, pad_idx)
        self.decoder = Decoder(vocab, emb_dim, hidden_dim, attn_dim)

    def forward(self, src, tgt_in, src_mask=None):
        enc_outputs, hidden = self.encoder(src)
        hidden = hidden.squeeze(0)
        logits, _, weights = self.decoder(tgt_in, enc_outputs, hidden, src_mask)
        return logits, weights

    def encode(self, src):
        return self.encoder(src)

    def decode(self, tgt_in, enc_outputs, hidden, src_mask=None):
        return self.decoder(tgt_in, enc_outputs, hidden, src_mask)


def build_model(config: Config = None) -> Seq2Seq:
    if config is None:
        config = get_config("smoke")
    return Seq2Seq(vocab=config.model_kwargs.get("vocab", 20),
                   emb_dim=config.model_kwargs.get("emb_dim", 16),
                   hidden_dim=config.model_kwargs.get("hidden_dim", 32),
                   attn_dim=config.model_kwargs.get("attn_dim", 32))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    src = torch.randint(1, 20, (4, 6))
    tgt = torch.randint(1, 20, (4, 5))
    logits, w = m(src, tgt)
    print("logits:", logits.shape, "attn:", w.shape)
