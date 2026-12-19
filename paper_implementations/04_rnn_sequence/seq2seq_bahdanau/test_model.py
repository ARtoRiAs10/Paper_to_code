"""Tests for Seq2Seq + Bahdanau attention."""
import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import Seq2Seq, BahdanauAttention, build_model


def test_encoder_outputs_shapes():
    m = build_model(get_config("smoke"))
    src = torch.randint(1, 20, (4, 6))
    outs, hidden = m.encode(src)
    assert outs.shape == (4, 6, 32)
    assert hidden.shape == (1, 4, 32)


def test_attention_weights_sum_to_one():
    attn = BahdanauAttention(32, 32)
    query = torch.randn(4, 32)
    keys = torch.randn(4, 6, 32)
    context, weights = attn(query, keys)
    assert weights.shape == (4, 6)
    assert torch.allclose(weights.sum(-1), torch.ones(4), atol=1e-5)
    assert context.shape == (4, 32)


def test_attention_masking():
    attn = BahdanauAttention(16, 16)
    query = torch.randn(2, 16)
    keys = torch.randn(2, 5, 16)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]])
    _, weights = attn(query, keys, mask)
    assert weights[0, 3:].abs().max() < 1e-6
    assert weights[1, 2:].abs().max() < 1e-6


def test_seq2seq_forward_shapes():
    m = build_model(get_config("smoke"))
    src = torch.randint(1, 20, (3, 7))
    tgt = torch.randint(1, 20, (3, 5))
    logits, weights = m(src, tgt)
    assert logits.shape == (3,5,20)
    assert weights.shape == (3, 5, 7)


def test_overfit_tiny_copy_task():
    torch.manual_seed(0)
    m = build_model(get_config("smoke"))
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    src = torch.tensor([[1,2,3,4,5], [5,4,3,2,1], [2,2,3,3,4], [1,1,1,2,2]])
    tgt_in = torch.tensor([[0,1,2,3,4], [0,5,4,3,2], [0,2,2,3,3], [0,1,1,1,2]])
    tgt_out = torch.tensor([[1,2,3,4,5], [5,4,3,2,1], [2,2,3,3,4], [1,1,1,2,2]])
    losses = []
    for _ in range(80):
        opt.zero_grad()
        logits, _ = m(src, tgt_in)
        loss = nn.functional.cross_entropy(logits.reshape(-1, 20), tgt_out.reshape(-1))
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.5


def test_gradients_flow():
    m = build_model(get_config("smoke"))
    logits, _ = m(torch.randint(1, 20, (2, 5)), torch.randint(1, 20, (2, 4)))
    logits.sum().backward()
    for name, p in m.named_parameters():
        if p.grad is not None:
            assert not torch.isnan(p.grad).any()
    assert m.encoder.embedding.weight.grad is not None
