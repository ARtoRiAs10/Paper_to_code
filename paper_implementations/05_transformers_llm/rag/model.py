"""RAG: TF-IDF retriever + extractive reader (Lewis et al. 2020)."""
from __future__ import annotations
import math
import re
from collections import Counter
from typing import Dict, List, Tuple


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class SimpleRetriever:
    def __init__(self, docs: List[str]):
        self.docs = list(docs)
        self.doc_tokens = [tokenize(d) for d in self.docs]
        self.vocab = sorted({t for toks in self.doc_tokens for t in toks})
        n = max(len(self.docs), 1)
        df = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        self.idf = {t: math.log((1 + n) / (1 + df[t])) + 1.0 for t in self.vocab}
        self.vectors = [self._vec(toks) for toks in self.doc_tokens]

    def _vec(self, tokens: List[str]) -> Dict[str, float]:
        tf = Counter(tokens)
        v = {t: c * self.idf[t] for t, c in tf.items() if t in self.idf}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def retrieve(self, query: str, k: int = 2) -> List[Tuple[int, float]]:
        qv = self._vec(tokenize(query))
        if not qv:
            return []
        scored = []
        for i, dv in enumerate(self.vectors):
            score = sum(qv[t] * dv.get(t, 0.0) for t in qv)
            scored.append((i, score))
        scored.sort(key=lambda t: (-t[1], t[0]))
        return scored[:k]


class MockReader:
    def answer(self, question: str, contexts: List[str]) -> str:
        if not contexts:
            return "I don't know"
        q = set(tokenize(question))
        best = max(contexts, key=lambda d: len(q & set(tokenize(d))))
        m = re.search(r"(?:is|are|was|at)\s+([^.]+)", best)
        if m:
            return m.group(1).strip()
        return best.strip().split(".")[0]


class RAGPipeline:
    def __init__(self, retriever: SimpleRetriever, reader: MockReader, k: int = 2):
        self.retriever = retriever
        self.reader = reader
        self.k = k

    def query(self, question: str) -> Dict:
        retrieved = self.retriever.retrieve(question, k=self.k)
        contexts = [self.retriever.docs[i] for i, _ in retrieved]
        return {
            "question": question,
            "answer": self.reader.answer(question, contexts),
            "retrieved_indices": [i for i, _ in retrieved],
            "scores": [s for _, s in retrieved],
            "contexts": contexts,
        }


if __name__ == "__main__":
    docs = ["The capital of France is Paris.", "The capital of Japan is Tokyo."]
    rag = RAGPipeline(SimpleRetriever(docs), MockReader())
    print(rag.query("What is the capital of France?"))
