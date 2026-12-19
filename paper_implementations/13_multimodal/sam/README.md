# SAM — Segment Anything

Kirillov et al. 2023, arXiv:2304.02643.

- `model.py`: `PatchImageEncoder`, `PromptEncoder` (point coords + label
  embeddings), `MaskDecoder` (mask query cross-attends to image and prompt
  tokens), `SAM`
- `test_model.py`: encoder/prompt shapes, mask shape, prompt sensitivity, image
  sensitivity, gradients
- Run: `cd paper_implementations/13_multimodal/sam && pytest test_model.py -v`
