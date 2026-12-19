"""YOUR TASK — 06 Retrieval-Augmented Generation (RAG).

Implement a tiny TF-IDF retriever and a RAG pipeline. Read the README.
Run: EXERCISE_IMPL=exercise pytest test_exercise.py -v
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Tuple


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokens."""
    raise NotImplementedError("TODO: tokenize")


class SimpleRetriever:
    def __init__(self, docs: List[str]):
        raise NotImplementedError("TODO: build TF-IDF vectors")

    def retrieve(self, query: str, k: int = 2) -> List[Tuple[int, float]]:
        """Return [(doc_index, cosine_score)] sorted desc, top-k."""
        raise NotImplementedError("TODO: retrieve top-k documents")


class MockReader:
    def answer(self, question: str, contexts: List[str]) -> str:
        """Pick the context with most overlapping tokens and extract the fact."""
        raise NotImplementedError("TODO: extractive mock reader")


class RAGPipeline:
    def __init__(self, retriever: SimpleRetriever, reader: MockReader, k: int = 2):
        self.retriever = retriever
        self.reader = reader
        self.k = k

    def query(self, question: str) -> Dict:
        """Return {'question','answer','retrieved_indices','scores','contexts'}."""
        raise NotImplementedError("TODO: implement RAG query")
