# Exercise 06 — Retrieval-Augmented Generation (RAG)

**Paper:** Lewis et al. 2020, *Retrieval-Augmented Generation for Knowledge-
Intensive NLP Tasks* (arXiv:2005.11401)

## Idea
```
question -> retriever (TF-IDF cosine over docs) -> top-k contexts
         -> reader(question, contexts) -> answer
```

## Your task
Implement in `exercise.py`:
- `tokenize(text)` → lowercase `[a-z0-9]+` tokens
- `SimpleRetriever(docs)`:
  - compute IDF `log((1+N)/(1+df)) + 1`, TF-IDF vectors (L2-normalised)
  - `retrieve(query, k=2)` → `[(doc_idx, cosine_score)]`, sorted desc
- `MockReader.answer(question, contexts)`:
  - pick context with most overlapping tokens
  - extract the phrase after `is/are/was/at` (regex `(?:is|are|was|at)\s+([^.]+)`)
  - `"I don't know"` when contexts are empty
- `RAGPipeline.query(question)` → dict with `question`, `answer`,
  `retrieved_indices`, `scores`, `contexts`

## Hints
- Score is dot product of L2-normalised TF-IDF vectors (cosine similarity).
- Sort by `(-score, index)` for deterministic ties.
- Empty query → `[]`; `k=1` returns one doc.

## Extend
Swap TF-IDF for BM25, or add a reranker; measure **hit-rate@k** for k=1,2,3.

## Run
```bash
cd next_steps/exercises/agentic/06_rag
pytest test_exercise.py -v
EXERCISE_IMPL=exercise pytest test_exercise.py -v
```
