# CLIP — Contrastive Language–Image Pretraining

Radford et al. 2021, arXiv:2103.00020.

- `model.py`: `ImageEncoder`, `TextEncoder`, `CLIP` with symmetric contrastive
  loss, learnable logit temperature, and `zero_shot_classify`
- `test_model.py`: normalised embeddings, logits symmetry, gradients, overfit,
  zero-shot classification
- Run: `cd paper_implementations/08_self_supervised/clip && pytest test_model.py -v`
