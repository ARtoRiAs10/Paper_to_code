# ConvNeXt

Liu et al. 2022, arXiv:2201.03545.

- `model.py`: `ConvNeXtBlock` (7×7 depthwise conv, LayerNorm, 1×1 inverted
  bottleneck, GELU, LayerScale), `ConvNeXt` with downsample stages + head
- `test_model.py`: block shape/residual, forward shape, LayerScale near-identity
  init, depthwise kernel config, gradients
- Run: `cd paper_implementations/06_vision_transformers/convnext && pytest test_model.py -v`
