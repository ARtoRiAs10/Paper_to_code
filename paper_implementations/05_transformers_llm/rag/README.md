# RAG — Retrieval-Augmented Generation

Lewis et al. 2020, arXiv:2005.11401.

- `model.py`: `SimpleRetriever` (TF-IDF cosine), `MockReader` (extractive),
  `RAGPipeline`
- `test_model.py`: tokenization, retrieval hit-rate@2, pipeline answers
- Run: `cd paper_implementations/05_transformers_llm/rag && pytest test_model.py -v`
