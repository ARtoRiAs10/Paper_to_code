"""Tests for 06 RAG."""
import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

impl = importlib.import_module(os.environ.get("EXERCISE_IMPL", "solution"))

DOCS = [
    "The capital of France is Paris.",
    "The capital of Japan is Tokyo.",
    "Water boils at 100 degrees Celsius.",
    "The speed of light is 299792458 m/s.",
    "The largest planet is Jupiter.",
]


def test_tokenize():
    assert impl.tokenize("The capital of France is Paris.") == [
        "the", "capital", "of", "france", "is", "paris"
    ]


def test_retrieve_finds_relevant_doc():
    r = impl.SimpleRetriever(DOCS)
    top = r.retrieve("What is the capital of France?", k=2)
    assert len(top) == 2
    assert top[0][0] == 0
    assert top[0][1] > 0


def test_retrieve_hit_rate_at_2():
    r = impl.SimpleRetriever(DOCS)
    questions = [
        ("What is the capital of France?", 0),
        ("What is the capital of Japan?", 1),
        ("What is the largest planet?", 4),
        ("What is the speed of light?", 3),
        ("At what temperature does water boil?", 2),
    ]
    hits = 0
    for q, gold in questions:
        idxs = [i for i, _ in r.retrieve(q, k=2)]
        hits += int(gold in idxs)
    assert hits == len(questions)


def test_retrieve_respects_k_and_empty_query():
    r = impl.SimpleRetriever(DOCS)
    assert len(r.retrieve("capital France", k=1)) == 1
    assert r.retrieve("", k=2) == []


def test_rag_pipeline_answers():
    rag = impl.RAGPipeline(impl.SimpleRetriever(DOCS), impl.MockReader(), k=2)
    res = rag.query("What is the capital of France?")
    assert "Paris" in res["answer"]
    assert res["retrieved_indices"][0] == 0
    assert len(res["contexts"]) == 2

    res2 = rag.query("Which is the largest planet?")
    assert "Jupiter" in res2["answer"]


def test_reader_handles_empty_contexts():
    reader = impl.MockReader()
    assert reader.answer("anything", []) in ("I don't know", "")
