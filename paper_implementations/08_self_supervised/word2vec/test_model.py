import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from preprocess import (build_vocab, preprocess_text, generate_training_pairs,
                        get_neg_sampling_probs)
from model import Word2Vec


def test_vocab_and_preprocessing():
    text = ["the", "cat", "sat", "the", "cat", "mat", "the", "dog"]
    vocab, idx2word = build_vocab(text, min_count=1)
    assert vocab["<unk>"] == 0
    assert len(vocab) == len(idx2word)
    assert idx2word[vocab["cat"]] == "cat"
    processed = preprocess_text(["the", "unknown"], vocab)
    assert processed == ["the", "<unk>"]


def test_training_pairs_and_neg_probs():
    text = ["the", "cat", "sat", "the", "cat", "mat"]
    vocab, idx2word = build_vocab(text, min_count=1)
    pairs = generate_training_pairs(text, vocab, window_size=2)
    assert len(pairs) > 0
    assert all(isinstance(c, int) and isinstance(o, int) for c, o in pairs)
    probs = get_neg_sampling_probs(text, vocab, idx2word)
    assert probs.shape == (len(idx2word),)
    assert np.isclose(probs.sum(), 1.0, atol=1e-5)


def test_word2vec_forward_and_backward():
    torch.manual_seed(0)
    m = Word2Vec(vocab_size=10, embedding_dim=8)
    center = torch.randint(0, 10, (4,))
    context = torch.randint(0, 10, (4,))
    negs = torch.randint(0, 10, (4, 3))
    loss = m(center, context, negs)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert m.input_embeddings.weight.grad is not None
