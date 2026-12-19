# Word2Vec (Skip-gram with negative sampling)

Mikolov et al. 2013: efficient estimation of word representations.

- `model.py`: `Word2Vec` (input/output embedding tables, negative-sampling loss)
- `preprocess.py`: `build_vocab`, `preprocess_text`, `subsample_text`,
  `generate_training_pairs`, `get_neg_sampling_probs`
- `train.py`, `main.py`, `example.py`: training / demo scripts
- `test_model.py`: vocab/preprocessing, training pairs, negative-sampling probs,
  forward/backward
- Run: `cd paper_implementations/08_self_supervised/word2vec && pytest test_model.py -v`
