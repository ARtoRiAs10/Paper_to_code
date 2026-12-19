# LLaVA — Visual Instruction Tuning

Liu et al. 2023, arXiv:2304.08485.

- `model.py`: `VisionEncoder` (patch conv), `Projector` (vision→LLM linear
  projection), `LLaVA` (concat image + text tokens → causal transformer → LM
  head), `generate`
- `test_model.py`: vision/projector shapes, forward shape/causality, image
  sensitivity, generation, gradients through vision + projection
- Run: `cd paper_implementations/13_multimodal/llava && pytest test_model.py -v`
