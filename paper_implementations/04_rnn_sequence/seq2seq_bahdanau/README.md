# Seq2Seq + Bahdanau Attention

Encoder–decoder sequence transduction with additive (Bahdanau) attention
(Sutskever et al. 2014, arXiv:1409.3215; Bahdanau et al. 2015, arXiv:1409.0473).

- `model.py`: `Encoder`, `BahdanauAttention` (score `v^T tanh(W1 s + W2 h)`),
  `Decoder`, `Seq2Seq`
- `test_model.py`: shapes, attention weights sum to 1, masking, toy copy overfit
- Run: `cd paper_implementations/04_rnn_sequence/seq2seq_bahdanau && pytest test_model.py -v`
