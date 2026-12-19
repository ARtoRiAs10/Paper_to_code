"""Tests for RAG."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from model import tokenize, SimpleRetriever, MockReader, RAGPipeline

DOCS = [
    "The capital of France is Paris.",
    "The capital of Japan is Tokyo.",
    "Water boils at 100 degrees Celsius.",
    "The speed of light is 299792458 m/s.",
    "The largest planet is Jupiter.",
]


def test_tokenize():
    assert tokenize("The capital of France is Paris.") == ["the","capital","of","france","is","paris"]


def test_retrieve_top_doc():
    r = SimpleRetriever(DOCS)
    top = r.retrieve("What is the capital of France?", k=2)
    assert len(top) == 2 and top[0][0] == 0 and top[0][1] > 0


def test_hit_rate_at_2():
    r = SimpleRetriever(DOCS)
    qs = [("What is the capital of France?", 0), ("What is the capital of Japan?", 1),
          ("What is the largest planet?", 4), ("What is the speed of light?", 3),
          ("At what temperature does water boil?", 2)]
    for q, gold in qs:
        assert gold in [i for i, _ in r.retrieve(q, k=2)]


def test_k_and_empty_query():
    r = SimpleRetriever(DOCS)
    assert len(r.retrieve("capital France", k=1)) == 1
    assert r.retrieve("", k=2) == []


def test_pipeline_answers():
    rag = RAGPipeline(SimpleRetriever(DOCS), MockReader(), k=2)
    res = rag.query("What is the capital of France?")
    assert "Paris" in res["answer"]
    assert res["retrieved_indices"][0] == 0
    assert "Jupiter" in rag.query("Which is the largest planet?")["answer"]


def test_reader_empty_contexts():
    assert MockReader().answer("anything", []) in ("I don't know", "")
