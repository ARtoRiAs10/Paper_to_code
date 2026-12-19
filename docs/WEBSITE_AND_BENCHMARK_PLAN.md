# Repo Reverse-Engineering Audit, Website & Benchmark Plan

> Reverse-engineering pass over `paper_implementations/` + plan for an
> **nn.labml.ai-style annotated documentation website** and a **cross-repo
> benchmark harness**.

---

## 1. Reverse-engineering audit (what the repo actually is)

### Directory layout
```
paper_implementations/
├── _template/                    # canonical template (config/model/train/eval/inference/test/benchmark)
├── 01_classic_ml/                # 7 papers  (numpy / sklearn)
├── 02_deep_learning_foundations/ # 4 papers  (gru, lstm, batchnorm, dropout)
├── 03_cnn/                       # 8 papers  (resnet, vgg, inception, densenet, mobilenetv2, unet, lenet, alexnet)
├── 04_rnn_sequence/              # empty
├── 05_transformers_llm/          # 7 papers  (transformer, bert, llama, llama2, mistral, mixtral, mamba)
├── 06_vision_transformers/       # empty
├── 07_generative_models/         # gan
├── 08_self_supervised/           # word2vec
├── 09_graph_neural_networks/     # empty
├── 10_reinforcement_learning/    # q_learning, dqn, reinforce, ppo
├── 11_adversarial_robustness/    # empty
├── 12_efficient_compression/     # 7 papers  (lora, qlora, flash_attention_2, ring_attention,
│                                 #             mixture_of_depths, bitnet, dora)
├── 13_multimodal/                # empty
├── 14_speech_audio/              # empty
├── 15_time_series/               # empty
├── 16_rl_trading/                # scaffold (Trading)
└── 17_theory_analysis/           # bias_variance, no_free_lunch
```

### Paper folder conventions
Two generations of folders exist:
1. **Template-based (new)** — `config.py`, `model.py`, `train.py`, `eval.py`,
   `inference.py`, `test_model.py`, `benchmark.py`, `paper.yaml`, `README.md`.
   Used by CNN core, GRU/LSTM, Transformer, and 12_efficient_compression papers.
2. **Legacy (migrated)** — loose `.py` scripts + `paper.yaml` only.
   Used by classic ML, batchnorm/dropout, GAN, word2vec, RL, theory.

### Gaps found (reverse-engineering result)
| Gap | Affected | Fix in this pass |
|---|---|---|
| Missing `test_*.py` | 12_efficient_compression/{bitnet,dora,mixture_of_depths}, llama2 (has), mixtral/mamba (has) | Added |
| Missing `README.md` | all 7 `12_efficient_compression/*`, mixtral/mamba (has) | Added |
| `paper.yaml` status stale (`planned`) | Phase 1/2 papers | Updated to `complete` |
| No unified benchmark across implementations | all | `scripts/benchmark_all.py` |
| No documentation website | all | `scripts/build_site.py` → `site/` |
| No equations / annotated explanations | all | Annotation + equation extraction in site builder |

### What the site needs to feel like `nn.labml.ai`
The labml pages are recognised for:
- **clean single-column reading** with title, authors, paper link;
- **sectioned explanations interleaved with code** (each `class`/`def` has a
  short prose explanation next to a numbered code listing);
- **rendered math** (LaTeX via MathJax) explaining the key equations;
- **dark/light theme** and a **sidebar with all papers**.

## 2. Website plan (`scripts/build_site.py`)

```
site/
├── index.html                 # searchable grid of all papers, grouped by field
├── benchmarks.html            # results table from benchmarks/results/summary.json
├── <field>/<slug>.html        # one labml-style annotated page per paper
└── assets/{style.css,app.js}
```

Per-paper page sections:
1. **Header** — title, authors, year, venue, arXiv link, keywords, status badge.
2. **Pivotal shift** — why the paper matters.
3. **Key equations** — LaTeX rendered with MathJax (per-paper equation map).
4. **Annotated implementation** — source split into top-level
   `class`/`function` blocks via Python `ast`, each showing numbered code +
   its docstring explanation side-by-side (the labml signature layout).
5. **Benchmarks** — params / latency / throughput for this paper (if measured).
6. **Resources** — link to source folder + README.

Site generation is static (no server required) — open `site/index.html`.

## 3. Benchmark plan (`scripts/benchmark_all.py`)

- Discovers every paper folder with `paper.yaml`.
- Uses a **factory registry** keyed by paper path giving
  `(model, input_factory)` for torch implementations;
  template folders are handled generically via `config.get_config("smoke")`
  + `model.build_model(config)`.
- Measures for each model (CPU, `smoke` config):
  - parameter count
  - forward latency (mean/median ms over `runs`)
  - throughput (samples/sec)
  - peak RSS (MB)
- Writes `benchmarks/results/summary.json` and `docs/BENCHMARKS.md`.
- Site builder reads `summary.json` to render the benchmarks page.

## 4. Execution order (done in this pass)
1. Fix Mixture-of-Depths router bug.
2. Finish Phase 2: BitNet, DoRA (+ tests/README).
3. Add README/tests where missing.
4. Update `paper.yaml` statuses + `plan.md` tracker.
5. Write `scripts/benchmark_all.py`; run it; write `docs/BENCHMARKS.md`.
6. Write `scripts/build_site.py`; build `site/` (reads benchmarks).
7. Update top-level README with website instructions.
