# SimCLR

Chen et al. 2020, arXiv:2002.05709.

- `model.py`: `Encoder`, `ProjectionHead`, `nt_xent_loss` (NT-Xent contrastive
  loss), `augment`, `SimCLR`
- `test_model.py`: identical-pair low loss, symmetry/range, shapes, augmentation
  determinism, overfit pair loss
- Run: `cd paper_implementations/08_self_supervised/simclr && pytest test_model.py -v`
