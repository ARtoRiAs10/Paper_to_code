# Swin Transformer

Liu et al. 2021, arXiv:2103.14030.

- `model.py`: `window_partition`/`window_reverse`, `WindowAttention` (window
  self-attention + relative position bias), `SwinBlock` with optional shifted
  windows, `PatchMerging` hierarchical downsampling, `SwinTransformer`
- `test_model.py`: window round-trip, attention shape, forward shape, finite
  output, gradients
- Run: `cd paper_implementations/06_vision_transformers/swin && pytest test_model.py -v`
