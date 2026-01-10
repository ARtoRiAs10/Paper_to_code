import torch.nn as nn
from encoder import Encoder
from decoder import Decoder
from embeddings import Embeddings
from masks import create_padding_mask, create_look_ahead_mask

class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, num_layers=6, 
                 num_heads=8, d_ff=2048, max_seq_len=512, dropout=0.1):
        super().__init__()
        self.enc_embed = Embeddings(src_vocab_size, d_model, max_seq_len, dropout)
        self.dec_embed = Embeddings(tgt_vocab_size, d_model, max_seq_len, dropout)
        self.encoder = Encoder(num_layers, d_model, num_heads, d_ff, dropout)
        self.decoder = Decoder(num_layers, d_model, num_heads, d_ff, dropout)
        self.fc = nn.Linear(d_model, tgt_vocab_size)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        if src_mask is None: src_mask = create_padding_mask(src)
        if tgt_mask is None:
            tgt_pad_mask = create_padding_mask(tgt)
            look_ahead_mask = create_look_ahead_mask(tgt.size(1))
            tgt_mask = tgt_pad_mask & look_ahead_mask.to(tgt.device)
        
        enc_out = self.encoder(self.enc_embed(src), src_mask)
        dec_out = self.decoder(self.dec_embed(tgt), enc_out, src_mask, tgt_mask)
        return self.fc(dec_out)