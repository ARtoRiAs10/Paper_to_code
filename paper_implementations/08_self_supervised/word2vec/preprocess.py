import numpy as np
import collections
import random

def read_text(file_path):
    with open(file_path, 'r') as f:
        text = f.read().lower().split()
    return text

def build_vocab(text, min_count=5):
    word_counts = collections.Counter(text)
    vocab = {'<unk>': 0}
    index_to_word = ['<unk>']
    for word, count in word_counts.items():
        if count >= min_count:
            vocab[word] = len(index_to_word)
            index_to_word.append(word)
    return vocab, index_to_word

def preprocess_text(text, vocab):
    return [word if word in vocab else '<unk>' for word in text]

def subsample_text(processed_text, threshold=1e-5):
    word_counts = collections.Counter(processed_text)
    total_words = len(processed_text)
    sampled_text = []
    for word in processed_text:
        count = word_counts[word]
        freq = count / total_words
        if freq > threshold:
            prob = 1 - np.sqrt(threshold / freq)
            if random.random() < prob:
                continue
        sampled_text.append(word)
    return sampled_text

def generate_training_pairs(sampled_text, vocab, window_size=5):
    word_to_idx = vocab
    sampled_indices = [word_to_idx[word] for word in sampled_text]
    data = []
    for i in range(len(sampled_indices)):
        center = sampled_indices[i]
        start = max(0, i - window_size)
        end = min(len(sampled_indices), i + window_size + 1)
        contexts = sampled_indices[start:i] + sampled_indices[i+1:end]
        for context in contexts:
            data.append((center, context))
    return data

def get_neg_sampling_probs(sampled_text, vocab, index_to_word):
    counts = np.zeros(len(index_to_word), dtype=np.float32)
    for word in sampled_text:
        idx = vocab.get(word, 0)
        counts[idx] += 1
    probs = counts ** 0.75
    probs /= probs.sum()
    return probs