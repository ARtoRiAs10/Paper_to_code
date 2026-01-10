import torch

def create_padding_mask(seq, pad_idx=0):
    return (seq != pad_idx).unsqueeze(1).unsqueeze(2)

def create_look_ahead_mask(seq_len):
    return torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()