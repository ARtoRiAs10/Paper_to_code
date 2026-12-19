# Latent Dirichlet Allocation

Blei, Ng & Jordan 2003: topic modeling with Dirichlet priors.

- `lda.py`: `LDA` (`fit` Gibbs-style updates, `get_topics`), `utils.py`
  (`dirichlet_sample`, `softmax`)
- `preprocessing.py`, `lda_sk.py`, `lda_gensim.py`: text preprocessing and
  scikit-learn / gensim reference versions (optional `nltk`)
- `test_model.py`: Dirichlet sampling, softmax, LDA fit & topic shapes
- Run: `cd paper_implementations/01_classic_ml/lda && pytest test_model.py -v`
