# BERT

Bidirectional Encoder Representations from Transformers (Devlin et al. 2019,
arXiv:1810.04805).

- `config.py` — `BertConfig`
- `embeddings.py` — word + position + token-type embeddings with LayerNorm
- `attention.py` — multi-head self-attention
- `encoder.py` — transformer encoder layer
- `model.py` — `BertModel` + `build_model()` smoke factory
- `pretrain.py` — masked-language-model pretraining scaffold
- `test_model.py` — shape, mask, gradients, determinism

Run: `cd paper_implementations/05_transformers_llm/bert && pytest test_model.py -v`
