import pytest
pytest.importorskip("nltk")

from preprocessing import TextPreprocessor
from lda import LDA

# Sample documents
documents = [
    "The cat in the hat",
    "The quick brown fox",
    "The lazy dog",
    "The fox and the cat",
    "The dog and the hat"
]

# Preprocess documents
preprocessor = TextPreprocessor()
processed_docs = [preprocessor.preprocess(doc) for doc in documents]
vocab = preprocessor.build_vocab(processed_docs)

# Convert documents to word indices
word_to_idx = {word: idx for idx, word in enumerate(vocab)}
docs_as_indices = [[word_to_idx[word] for word in doc] for doc in processed_docs]

# LDA parameters
num_topics = 2
num_words = len(vocab)

# Train LDA
lda = LDA(num_topics, num_words)
lda.fit(docs_as_indices, max_iter=50)

# Get topics
topics = lda.get_topics(top_n=5)
for topic_idx, topic in enumerate(topics):
    print(f"Topic {topic_idx + 1}: {[list(vocab.keys())[idx] for idx in topic]}")