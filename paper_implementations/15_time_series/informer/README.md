# Informer

Zhou et al. 2020, arXiv:2012.07436.

- `model.py`: `prob_sparse_attention` (top-u active queries by
  `max(S) − mean(S)`, non-selected queries get mean V), `InformerLayer`, `Informer`
- `test_model.py`: ProbSparse shapes/selected count, mean-value fill for
  inactive queries, forward + overfit tiny series, gradients
- Run: `cd paper_implementations/15_time_series/informer && pytest test_model.py -v`
