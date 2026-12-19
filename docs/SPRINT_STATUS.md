# Sprint Status — Paper-to-Code

Status after the sprint-completion pass. Based on the sprints in
`IMPLEMENTATION_PLAN.md`, `IMPROVEMENT_PLAN.md` and `next_steps/`.

## Summary

| Sprint | Theme | Before | After | Status |
|--------|-------|--------|-------|--------|
| 0 | Bootstrap (template, scripts, CI, deps) | done (mostly) | — | ✅ essentially complete |
| 1 | CNN core (VGG, ResNet, Inception, DenseNet, MobileNetV2, U-Net) | 6/6 | — | ✅ complete |
| 2 | DL foundations + RNN | GRU, LSTM | + AdamW, LayerNorm/RMSNorm, Xavier/He init, Seq2Seq+Bahdanau | ✅ core complete (Transformer-XL, Performer still open) |
| 3 | Transformers, LLM, agentic | LLaMA, LLaMA2, Mistral, Mixtral, Mamba, Transformer, BERT(partial), LoRA | + GPT-mini, BERT tests/complete, DPO, RAG, CoT+Self-Consistency, ReAct, Reflexion, Tree-of-Thoughts | ✅ core complete (KTO, Todoformer, LATS/RAG variants open) |
| 4 | Generative + SSL | GAN | + VAE, DDPM, CLIP | 🟡 core done (VQ-VAE, DDIM, DiT, Flow Matching, SimCLR, MoCo, BYOL, DINO, MAE, DCGAN/WGAN/StyleGAN open) |
| 5 | ViT + efficient | LoRA, QLoRA, BitNet, DoRA, FlashAttention-2, Ring Attention, MoD | + ViT | 🟡 core done (DeiT, Swin, DINOv2, ConvNeXt, KD, pruning, QAT, speculative decoding open) |
| 6 | GNN | — | + GCN, GAT, GraphSAGE | 🟡 core done (DeepWalk, node2vec, GIN, MPNN, Graphormer, HGT, TGN, DiGress, EGNN open) |
| 7 | RL + adversarial | q_learning, dqn, reinforce, ppo (legacy) | + FGSM, PGD, Double DQN, Dueling DQN | 🟡 core done (PER, Rainbow, A3C, SAC, TD3, AlphaZero, Decision Transformer, C&W, AutoAttack, TRADES, randomized smoothing open) |
| 8 | Multimodal, speech, TS, theory | word2vec, bias/variance, no-free-lunch | + Double Descent, Scaling Laws, PatchTST | 🟡 started (CLIP in SSL, SAM, LLaVA, BLIP-2, Whisper, wav2vec2, WaveNet, N-BEATS, Informer, TFT open) |
| 9 | Hardening & release | website, benchmarks, 3D art, roadmap, agentic lab | + evaluation harness starter, sprint status | 🟡 in progress (coverage ≥ 90 %, nightly CI, eval-all, v1.0 tag open) |

## Implemented in this pass (22 new paper folders)

| Sprint | Folder | Tests |
|--------|--------|-------|
| 2 | `02_deep_learning_foundations/adamw` | 6 |
| 2 | `02_deep_learning_foundations/layernorm_rmsnorm` | 7 |
| 2 | `02_deep_learning_foundations/init_schemes` | 7 |
| 2 | `04_rnn_sequence/seq2seq_bahdanau` | 6 |
| 3 | `05_transformers_llm/gpt_mini` | 6 |
| 3 | `05_transformers_llm/bert` (tests + README + status) | 5 |
| 3 | `05_transformers_llm/dpo` | 6 |
| 3 | `05_transformers_llm/rag` | 6 |
| 3 | `10_reinforcement_learning/agentic_llm/cot_self_consistency` | 5 |
| 3 | `10_reinforcement_learning/agentic_llm/react` | 6 |
| 3 | `10_reinforcement_learning/agentic_llm/reflexion` | 5 |
| 3 | `10_reinforcement_learning/agentic_llm/tree_of_thoughts` | 5 |
| 4 | `07_generative_models/vae` | 6 |
| 4 | `07_generative_models/ddpm` | 6 |
| 4 | `08_self_supervised/clip` | 5 |
| 5 | `06_vision_transformers/vit` | 5 |
| 6 | `09_graph_neural_networks/gcn` | 4 |
| 6 | `09_graph_neural_networks/gat` | 4 |
| 6 | `09_graph_neural_networks/graphsage` | 4 |
| 7 | `11_adversarial_robustness/fgsm` | 5 |
| 7 | `11_adversarial_robustness/pgd` | 5 |
| 7 | `10_reinforcement_learning/value_based/double_dqn` | 6 |
| 7 | `10_reinforcement_learning/value_based/dueling_dqn` | 5 |
| 8 | `17_theory_analysis/double_descent` | 6 |
| 8 | `17_theory_analysis/scaling_laws` | 5 |
| 8 | `15_time_series/patchtst` | 5 |

All new folders follow the template layout (`paper.yaml`, `config.py` / model,
`test_model.py`, `README.md`), are included in `scripts/benchmark_all.py`
(67 papers discovered), and appear in the website automatically.

## Remaining backlog (prioritised)

- **Sprint 4**: DCGAN / WGAN-GP / StyleGAN-min, VQ-VAE, DDIM, Latent Diffusion,
  DiT, Flow Matching, Consistency Models, SimCLR, MoCo, BYOL, DINO, MAE.
- **Sprint 5**: DeiT, Swin, DINOv2, ConvNeXt; knowledge distillation, pruning,
  QAT/PTQ, speculative decoding.
- **Sprint 6**: DeepWalk, node2vec, GIN, MPNN, Graphormer, HGT, TGN, DiGress, EGNN.
- **Sprint 7**: PER, Rainbow, A3C, SAC, TD3, AlphaZero, Decision Transformer,
  MuZero skeleton; C&W, AutoAttack, TRADES, randomized smoothing.
- **Sprint 8**: SAM, LLaVA, BLIP-2, Whisper, wav2vec2, WaveNet; N-BEATS,
  Informer, TFT; more agentic papers (Toolformer, LATS, multi-agent).
- **Sprint 9**: `scripts/evaluate_all.py` across all papers, coverage ≥ 90 %,
  nightly CI workflow, site evaluation page, tag v1.0.
- Some legacy migrated papers (classic ML, GAN, word2vec, RL) still use
  script-style layouts without the full template/test suite.

## Commands

```bash
python scripts/benchmark_all.py --runs 10 --write-md docs/BENCHMARKS.md
python scripts/make_art.py
python scripts/build_site.py
python next_steps/evaluation/eval_harness.py
```

---

## Second sprint-completion pass (continuation)

Added another **36 paper folders** across Sprints 4–8 plus the evaluation pipeline:

| Sprint | Added in second pass |
|--------|----------------------|
| 4 — Generative / SSL | **DCGAN**, **WGAN-GP**, **VQ-VAE**, **DDIM**, **DiT**, **Flow Matching**, **Consistency Models**, **SimCLR**, **BYOL**, **DINO**, **MAE** |
| 5 — Vision Transformers / Efficient | **DeiT**, **Swin**, **ConvNeXt**, **Knowledge Distillation**, **Pruning / Lottery Ticket**, **QAT**, **Speculative Decoding** |
| 6 — GNN | **DeepWalk**, **node2vec**, **GIN**, **EGNN** |
| 7 — RL / Adversarial | **Prioritized Experience Replay**, **SAC**, **TD3**, **Decision Transformer**, **C&W L2**, **TRADES**, **Randomized Smoothing** |
| 8 — Multimodal / Speech / TS / Agentic | **SAM**, **LLaVA**, **WaveNet**, **N-BEATS**, **Informer**, **Toolformer**, **LATS** |
| 9 — Evaluation & Release | **`scripts/evaluate_all.py`** → `docs/EVALUATION.md`, `benchmarks/results/eval_summary.json`; **Evaluation page** on the website (`site/evaluation.html`); benchmark harness extended to all new fields (103 papers discovered, 65 built torch models benchmarked); 3D art + site regenerated |

### Updated status

| Sprint | Status after second pass |
|--------|--------------------------|
| 4 | ✅ core + most P0/P1 done (still open: StyleGAN-min, Latent Diffusion, DINOv2, MoCo, BYOL variants) |
| 5 | ✅ core + KD/pruning/QAT/speculative done (still open: DINOv2, EfficientNet-style scaling, small extra variants) |
| 6 | ✅ core done (still open: MPNN, Graphormer, HGT, TGN, DiGress, temporal/heterogeneous GNNs) |
| 7 | ✅ core done (still open: Rainbow/A3C/AlphaZero/MuZero/TD3 variants, AutoAttack) |
| 8 | ✅ core done (still open: BLIP-2, Whisper, wav2vec2, N-BEATS variants, TFT, multi-agent) |
| 9 | 🟡 evaluation pipeline + eval page + benchmarks done; remaining: coverage ≥90 %, nightly CI workflow, v1.0 tag |

### Current totals
- **103 papers** with `paper.yaml` (all `status: complete` for implemented folders)
- **~60 per-paper test suites**, all passing (LDA skipped: optional `nltk` absent)
- **64 built torch models benchmarked**; 3D benchmark art + annotated website rebuilt (103 paper pages + Roadmap + Agentic Lab + Evaluation)

---

## Final completeness pass

- Added `test_model.py` + `README.md` to the remaining **18 legacy-migrated folders**
  (classic ML, batchnorm/dropout, AlexNet, LeNet, GAN/DCGAN, word2vec, REINFORCE,
  DQN, Q-learning, bias–variance, no-free-lunch) -> **103/103 papers have tests and README**
- Fixed legacy import-time side effects (training loops / dataset downloads guarded
  under `__main__`, optional `sklearn`/`gym` imports made lazy, GAN 28×28 shapes,
  Perceptron scalar bias, L2 regularization numpy import, No-Free-Lunch datasets
  made pure-NumPy)
- Final inventory: **103/103 status complete, 103 with tests, 103 with README,
  65 torch models benchmarked**, `docs/EVALUATION.md` + `site/evaluation.html` regenerated
- All per-paper test suites pass; 3 tests skip gracefully where optional
  `sklearn`/`nltk` are not installed
