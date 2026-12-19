# Speculative Decoding

Leviathan, Kalman & Matias 2022, arXiv:2211.17192.

- `model.py`: `greedy_decode` (reference) and `speculative_decode` — draft model
  proposes `draft_k` tokens; target verifies in one parallel round; accepted
  prefix + correction/bonus token emitted; returns sequence + stats
- `test_model.py`: exact match with greedy under perfect / bad / partial drafts,
  output length, draft_k effect on target rounds
- Run: `cd paper_implementations/12_efficient_compression/speculative_decoding && pytest test_model.py -v`
