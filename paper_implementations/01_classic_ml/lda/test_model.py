import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from utils import dirichlet_sample, softmax
from lda import LDA


def test_dirichlet_sample_shape_and_sums():
    np.random.seed(0)
    s = dirichlet_sample([1.0, 1.0, 1.0], 4)
    assert s.shape == (4, 3)
    assert np.allclose(s.sum(axis=1), np.ones(4), atol=1e-6)
    assert (s >= 0).all()


def test_softmax_sums_to_one():
    x = np.array([1.0, 2.0, 3.0])
    p = softmax(x)
    assert np.isclose(p.sum(), 1.0)
    assert p[2] > p[0] > 0


def test_lda_fit_and_topics():
    np.random.seed(0)
    lda = LDA(num_topics=2, num_words=5, alpha=0.5, beta=0.5)
    docs = [[0, 1, 2], [1, 2, 3], [0, 3, 4]]
    lda.fit(docs, max_iter=2)
    topics = lda.get_topics(top_n=2)
    assert len(topics) == 2
    assert all(len(t) == 2 for t in topics)
    assert lda.topic_word.shape == (2, 5)
    assert lda.doc_topic.shape == (3, 2)
