"""Reference solution — 06 Retrieval-Augmented Generation (RAG)."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Tuple


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class SimpleRetriever:
    """TF-IDF cosine retriever (pure Python, no deps)."""

    def __init__(self, docs: List[str]):
        self.docs = list(docs)
        self.doc_tokens = [tokenize(d) for d in self.docs]
        self.vocab = sorted({tok for toks in self.doc_tokens for tok in toks})
        self.idf: Dict[str, float] = {}
        n = max(len(self.docs), 1)
        df = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        for tok in self.vocab:
            self.idf[tok] = math.log((1 + n) / (1 + df[tok])) + 1.0
        self.vectors = [self._vectorize(toks) for toks in self.doc_tokens]

    def _vectorize(self, tokens: List[str]) -> Dict[str, float]:
        tf = Counter(tokens)
        vec = {tok: cnt * self.idf[tok] for tok, cnt in tf.items() if tok in self.idf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {tok: v / norm for tok, v in vec.items()}

    def retrieve(self, query: str, k: int = 2) -> List[Tuple[int, float]]:
        q_vec = self._vectorize(tokenize(query))
        if not q_vec:
            return []
        scored = []
        for idx, d_vec in enumerate(self.vectors):
            score = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
            scored.append((idx, score))
        scored.sort(key=lambda t: (-t[1], t[0]))
        return scored[:k]


class MockReader:
    """Extractive reader: return the fact phrase from the best context."""

    def answer(self, question: str, contexts: List[str]) -> str:
        if not contexts:
            return "I don't know"
        q_toks = set(tokenize(question))
        best_doc = max(contexts, key=lambda d: len(q_toks & set(tokenize(d))))
        m = re.search(r"(?:is|are|was|at)\s+([^.]+)", best_doc)
        if m:
            return m.group(1).strip()
        return best_doc.strip().split(".")[0]


class RAGPipeline:
    """Retrieve top-k documents, then read an answer from them."""

    def __init__(self, retriever: SimpleRetriever, reader: MockReader, k: int = 2):
        self.retriever = retriever
        self.reader = reader
        self.k = k

    def query(self, question: str) -> Dict:
        retrieved = self.retriever.retrieve(question, k=self.k)
        contexts = [self.retriever.docs[idx] for idx, _ in retrieved]
        answer = self.reader.answer(question, contexts)
        return {
            "question": question,
            "answer": answer,
            "retrieved_indices": [idx for idx, _ in retrieved],
            "scores": [score for _, score in retrieved],
            "contexts": contexts,
        }
