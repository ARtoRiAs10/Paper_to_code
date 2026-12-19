"""Tests for BERT."""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import BertConfig
from model import BertModel, build_model


def small_cfg():
    return BertConfig(vocab_size=100, hidden_size=32, num_hidden_layers=2,
                      num_attention_heads=4, intermediate_size=64,
                      max_position_embeddings=32)


def test_forward_shape():
    m = BertModel(small_cfg())
    x = torch.randint(0, 100, (2, 12))
    out = m(x)
    assert out.shape == (2, 12, 32)


def test_build_model_smoke():
    m = build_model()
    x = torch.randint(0, 1000, (2, 16))
    out = m(x)
    assert out.shape == (2, 16, 128)


def test_attention_mask_and_token_types():
    m = BertModel(small_cfg()).eval()
    x = torch.randint(0, 100, (2, 8))
    mask = torch.ones_like(x)
    mask[:, -2:] = 0
    types = torch.zeros_like(x)
    with torch.no_grad():
        out1 = m(x, token_type_ids=types, attention_mask=mask)
        out2 = m(x, token_type_ids=types, attention_mask=torch.ones_like(x))
    assert out1.shape == (2, 8, 32)
    assert not torch.allclose(out1, out2)


def test_gradients_flow():
    m = BertModel(small_cfg())
    x = torch.randint(0, 100, (2, 8))
    m(x).pow(2).mean().backward()
    assert m.embeddings.word_embeddings.weight.grad is not None


def test_deterministic_eval():
    torch.manual_seed(0)
    m = BertModel(small_cfg()).eval()
    x = torch.randint(0, 100, (1, 6))
    with torch.no_grad():
        a = m(x); b = m(x)
    assert torch.allclose(a, b)
