# ViT — Vision Transformer

Dosovitskiy et al. 2020, arXiv:2010.11929.

- `model.py`: `PatchEmbed` (Conv2d patch projection), `ViT` with CLS token +
  learnable positional embeddings + `nn.TransformerEncoder`, `build_model`
- `test_model.py`: patch token count, forward shape, CLS/pos embeddings,
  overfit tiny batch, gradients
- Run: `cd paper_implementations/06_vision_transformers/vit && pytest test_model.py -v`
