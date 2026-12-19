# GPT-mini

A small decoder-only GPT (Radford et al. 2018/2019) built from scratch.

- `model.py`: causal self-attention, pre-LN blocks, GELU MLP, weight tying,
  `generate()`, `build_model()`
- `test_model.py`: shapes, causality, generation, overfit a tiny batch, gradients
- Run: `cd paper_implementations/05_transformers_llm/gpt_mini && pytest test_model.py -v`
