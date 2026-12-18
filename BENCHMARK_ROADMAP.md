# Benchmark Roadmap — Paper-to-Code

Companion to `IMPROVEMENT_PLAN.md` and `IMPLEMENTATION_PLAN.md`. Defines **what we measure, on what data,
with what hardware, and when**.

---

## 1. Benchmark Goals

1. Prove each implementation **actually works** (sanity) and **matches the paper** (fidelity).
2. Provide **comparable numbers** across architectures (params, FLOPs, speed, memory, accuracy).
3. Enable **regression detection** via CI (no silent accuracy/throughput drops).
4. Be **reproducible**: fixed seeds, pinned envs, recorded commit + hardware.
5. Stay **cheap**: every paper has a CPU smoke metric; heavy metrics are optional GPU runs.

---

## 2. Metric Taxonomy

| Category | Metrics | Tooling |
|---|---|---|
| **Quality** | Accuracy, top‑1/top‑5, F1, mAP, BLEU, perplexity, reward, AUC, MSE | task code |
| **Efficiency** | #params, FLOPs/MACs, peak GPU mem, train step time, throughput (samples/s), latency (ms), tokens/s | `fvcore`/`thop`, `torch.profiler`, `timeit` |
| **Convergence** | steps/epochs to target, wall‑clock to target | train logs |
| **Robustness** | accuracy under FGSM/PGD/autoattack, certified radius | adversarial suite |
| **Reproducibility** | std over 3 seeds, determinism bit‑exact on CPU | test harness |
| **System** | disk size (checkpoint), export size (ONNX) | scripts |

### Standard result record (JSON)
```json
{
  "paper": "03_cnn/resnet",
  "config": "cifar",
  "commit": "abc1234",
  "seed": 42,
  "hardware": "1x NVIDIA A100 40GB",
  "dataset": "CIFAR-10",
  "metrics": {
    "params": 11689512,
    "flops_g": 0.56,
    "top1": 0.934,
    "train_sec_per_epoch": 42.1,
    "peak_mem_mb": 3120,
    "throughput_samples_per_s": 3040
  },
  "paper_reported": {"top1": 0.934},
  "verified": true,
  "timestamp": "2025-01-01T00:00:00Z"
}
```
Stored under `benchmarks/results/<field>/<paper>/<config>.json`; aggregated into `docs/BENCHMARKS.md`.

---

## 3. Datasets by Field

| Field | Primary dataset | Smoke dataset | Metrics |
|---|---|---|---|
| Classic ML | UCI / synthetic (`make_classification`, `load_breast_cancer`) | synthetic 1k | Accuracy, F1, log‑loss |
| DL Foundations | MNIST / FashionMNIST | MNIST subset | Accuracy, loss |
| CNN | CIFAR‑10 (primary), CIFAR‑100, ImageNet‑1k (subset/full) | CIFAR‑10 1k | Top‑1, top‑5, params, FLOPs |
| RNN / Sequence | WikiText‑2, char‑level PTB, copy task | tiny char corpus | Perplexity, BLEU (MT), exact match |
| Transformers / LLM | WikiText‑103/2, OpenWebText subset, GLUE subset | tiny Shakespeare char | Perplexity, GLUE acc, latency, tokens/s |
| Vision Transformers | CIFAR‑10, ImageNet‑1k, fine‑tune tasks | CIFAR‑10 1k | Top‑1, params, FLOPs |
| Generative | MNIST/FashionMNIST, CIFAR‑10, CelebA‑64 | MNIST 8k | FID, IS, sample time, likelihood (VAE/flow) |
| SSL | CIFAR‑10 linear probe, STL‑10, ImageNet‑100 | CIFAR‑10 10k | Linear‑probe acc, k‑NN acc, pretrain time |
| GNN | Cora, CiteSeer, PubMed; OGB (`ogbn-arxiv`, `ogbg-molhiv`, `ogbl-ppa`); ZINC/QM9 | Cora (2708 nodes) / small ZINC | Accuracy, ROC‑AUC, RMSE, MAE, epochs to target |
| RL | CartPole‑v1, MuJoCo (HalfCheetah, Hopper, Walker2d), Atari subset, Atari 100k | CartPole | Return, sample efficiency, success rate |
| Agentic | WebShop, AlfWorld, ToolBench, custom tool env | mock 3‑tool env | Task success, #steps, tool‑call accuracy |
| Adversarial | CIFAR‑10, MNIST, ImageNet subset | MNIST/CIFAR 1k | Clean acc, robust acc (PGD‑10/20/50), certified radius |
| Efficient / Compression | CIFAR‑10, GLUE, LLM perplexity | CIFAR‑10 / tiny LM | Compression ratio, speedup, accuracy delta |
| Multimodal | MSCOCO retrieval, VQAv2 subset, Flickr30k | tiny 1k image‑caption | R@1/5/10, VQA acc, CIDEr |
| Speech / Audio | LibriSpeech (100h), Speech Commands | tiny 10‑class subset | WER, accuracy |
| Time Series | ETTh1/h2, M4, Electricity, Weather | synthetic sine/AR | MAE, MSE, sMAPE |
| RL Trading | BTC/ETH daily, S&P 500 (backtest) | synthetic random walk | Sharpe, max drawdown, cumulative return |
| Theory | synthetic 1D/2D regression, CIFAR residency | tiny | loss curves, double‑descent plots, scaling‑law R² |

---

## 4. Hardware & Compute Tiers

| Tier | Hardware | Used for | Time budget |
|---|---|---|---|
| **T0 — Laptop/CI CPU** | 2–4 vCPU | smoke tests, tiny configs | <1 min/paper |
| **T1 — 1× consumer GPU** | RTX 3090/4090 24GB | CIFAR, MNIST, GNN Cora, CartPole, small LLM | 5–60 min/paper |
| **T2 — 1× A100 40/80GB** | A100 | ImageNet subset, ViT, diffusion CIFAR, MuJoCo | 1–12 h/paper |
| **T3 — 4–8× A100/H100** | multi‑GPU | ImageNet full, LLaMA small, Stable Diffusion | 1–3 days/paper |
| **T4 — spot/cloud** | optional | paper‑scale reproduction | on demand |

**Budget estimate (first 6 months):** ~400–800 A100‑hours for T2/T3 runs + negligible CPU CI.

### Cost control rules
- No benchmark runs on PRs beyond T0.
- Cache datasets and tokenizers in CI/volume.
- Use gradient accumulation / mixed precision; cap max steps for convergence curves.
- Distilled "reference" configs for huge models (report `scaled_reproduction: true`).

---

## 5. Benchmark Phases (aligned with implementation sprints)

### Phase B0 — Harness & Baseline (Weeks 1–2)
- [ ] Create `benchmarks/` dir + JSON schema + `scripts/run_benchmarks.py`.
- [ ] Add `benchmark.py` template (params, FLOPs, throughput, peak mem).
- [ ] Record **baseline smoke metrics** for all existing papers.
- [ ] Create `docs/BENCHMARKS.md` auto‑table generator.
- **Exit:** `make bench-smoke` produces JSON + markdown for existing papers.

### Phase B1 — CNN Benchmarks (Weeks 3–4)
- [ ] CIFAR‑10 training for VGG/ResNet/Inception/DenseNet/MobileNet; 3 seeds.
- [ ] Params/FLOPs table vs paper.
- [ ] Optional ImageNet‑1k subset (e.g., 100 classes) sanity.
- **Targets:** ResNet‑18 CIFAR‑10 ≥ 93% (paper ~93.3%); VGG‑16 ≥ 91%.
- **Exit:** `docs/BENCHMARKS.md#cnn` filled; regression thresholds set in CI.

### Phase B2 — Sequence & Transformer Benchmarks (Weeks 5–8)
- [ ] Copy task for LSTM/GRU; char‑level Shakespeare perplexity for GPT‑mini/Transformer.
- [ ] WikiText‑2 perplexity for GPT‑mini, Transformer‑XL/Performer (small dims).
- [ ] MT BLEU on tiny Multi30k for Seq2Seq/Bahdanau.
- [ ] LoRA: trainable% vs full fine‑tune accuracy on a GLUE subset.
- **Targets:** Transformer smoke loss decreases; GPT‑mini perplexity below bigram baseline.

### Phase B3 — Generative & SSL Benchmarks (Weeks 9–10)
- [ ] VAE: ELBO on MNIST; sampling visual check.
- [ ] DDPM: FID on MNIST/FashionMNIST/CIFAR‑10 (small config); sample time.
- [ ] GAN/DCGAN/WGAN: FID/IS on MNIST/CIFAR.
- [ ] SSL: SimCLR/MoCo/BYOL/DINO linear probe on CIFAR‑10; CLIP zero‑shot retrieval R@1.
- **Targets:** FID decreases over training; SSL linear probe > supervised‑from‑scratch at low labels.

### Phase B4 — ViT & Efficient Benchmarks (Weeks 11–12)
- [ ] ViT/DeiT/Swin CIFAR‑10 accuracy + params/FLOPs.
- [ ] KD: student accuracy vs teacher; params/speed ratio.
- [ ] Pruning: sparsity vs accuracy curve.
- [ ] Quantization: INT8 accuracy drop + latency speedup.
- [ ] LoRA/QLoRA memory savings vs full fine‑tune.
- **Targets:** ViT‑tiny CIFAR‑10 ≥ 90%; INT8 accuracy drop ≤ 1%.

### Phase B5 — GNN Benchmarks (Weeks 13–14)
- [ ] Cora/CiteSeer/PubMed node classification (fixed splits, 3 seeds).
- [ ] OGB `ogbn-arxiv` (optional), `ogbg-molhiv` ROC‑AUC, `ogbl-ppa` Hits@100.
- [ ] Molecule: ZINC MAE / QM9 MAE for SchNet/EGNN/DimeNet.
- [ ] Graph generation: DiGress/GraphRNN on small graphs (MMD metrics).
- [ ] WL‑test expressiveness unit check for GIN vs GCN.
- **Targets:** GCN/GAT/GraphSAGE Cora ≈ 81–84%; GIN molhiv within ~2 pts of paper.

### Phase B6 — RL & Adversarial Benchmarks (Weeks 15–16)
- [ ] CartPole: DQN/PPO/SAC return ≥ 195 within N episodes; learning curves.
- [ ] MuJoCo: SAC/TD3/PPO final return vs paper (report ±).
- [ ] Atari subset (Pong/Breakout) DQN/Rainbow score vs paper.
- [ ] AlphaZero on tiny game (Tic‑Tac‑Toe / Connect4 4x4).
- [ ] Adversarial: clean acc & PGD‑20 robust acc for FGSM/PGD/TRADES; AutoAttack eval; certified radius.
- **Targets:** PPO CartPole solved; PGD robust acc > 40% on CIFAR‑10 small model; TRADES > PGD‑AT baseline.

### Phase B7 — Multimodal, Speech, TS, Theory (Weeks 17–18)
- [ ] CLIP/BLIP‑2 retrieval on tiny COCO/Flickr subset.
- [ ] Whisper WER on LibriSpeech‑100 subset; wav2vec2 linear probe.
- [ ] Time series: MAE/ MSE on ETTh1 + synthetic; compare to naive baseline.
- [ ] Theory: generate double‑descent / scaling‑law / grokking figures.
- [ ] Trading RL: backtest Sharpe/max‑drawdown on BTC/ETH daily with walk‑forward split.
- **Targets:** all have smoke numbers; figures match paper qualitatively.

### Phase B8 — Hardening & Dashboard (Weeks 19–20)
- [ ] Nightly/weekly GPU benchmark workflow.
- [ ] Regression alerts (accuracy drop > 1% or speed drop > 15%).
- [ ] Benchmark dashboard (static HTML/Streamlit) + leaderboards per field.
- [ ] Publish `v1.0` benchmark report with commit hashes + hardware.
- **Exit:** `docs/BENCHMARKS.md` complete for all v1.0 papers.

---

## 6. Benchmark Harness Design

```
benchmarks/
├── schema.json              # JSON schema for a result record
├── results/                 # committed JSON results (smoke + key GPU runs)
│   └── <field>/<paper>/<config>.json
├── configs/                 # benchmark configs (dataset/hw presets)
└── leaderboard.py           # aggregates JSON -> markdown/HTML

scripts/
├── run_benchmarks.py        # --field, --paper, --config, --hardware-tier
├── smoke_test_all.py        # T0 only
└── verify_reproducibility.py
```

### Runner CLI
```bash
python scripts/run_benchmarks.py --paper 03_cnn/resnet --config cifar --seed 42
python scripts/run_benchmarks.py --field 09_graph_neural_networks --config smoke
python scripts/run_benchmarks.py --all --tier t0 --write-md docs/BENCHMARKS.md
```

### Standard `benchmark.py` interface
```python
def measure(model, input_shape, device, n_runs=100):
    return {
        "params": count_params(model),
        "flops_g": flops(model, input_shape),
        "latency_ms": latency(model, input_shape, device, n_runs),
        "peak_mem_mb": peak_mem(model, input_shape, device),
    }
```

### Regression gates (CI)
| Metric | Fail if |
|---|---|
| Smoke accuracy | drops > 3% from stored baseline |
| Params/FLOPs | differ from stored baseline (forces explicit update) |
| Smoke runtime | > 2× baseline |
| Determinism | output mismatch with same seed |

---

## 7. Reporting Format (`docs/BENCHMARKS.md`)

One table per field, e.g.:

### CNN — CIFAR‑10 (1× A100, seed 42)
| Model | Params (M) | FLOPs (G) | Top‑1 (%) | Paper (%) | Δ | Train s/epoch | Status |
|---|---|---|---|---|---|---|---|
| VGG‑16 | 138.4 | 0.31 | 91.2 | 91.4 | −0.2 | 85 | ✅ |
| ResNet‑18 | 11.2 | 0.56 | 93.4 | 93.3 | +0.1 | 42 | ✅ |
| DenseNet‑121 | 7.0 | 0.29 | 93.1 | 93.0 | +0.1 | 55 | ✅ |

### GNN — Cora (3 seeds, mean ± std)
| Model | Params | Acc (%) | Paper (%) | Δ | Config |
|---|---|---|---|---|---|
| GCN | 143k | 81.5 ± 0.4 | 81.5 | 0.0 | smoke/cora |
| GAT | 1.4M | 83.0 ± 0.5 | 83.0 | 0.0 | paper |
| GraphSAGE | 0.5M | 82.1 ± 0.3 | 82.2 | −0.1 | paper |

Each table includes a footnote with hardware, commit, and command to reproduce.

---

## 8. Benchmark KPIs

| Metric | 3 months | 6 months |
|---|---|---|
| Papers with smoke metrics | 40 | 120 |
| Papers with paper‑scale metrics | 15 | 60 |
| Reproduction within ±2% | 10 | 50 |
| Benchmark CI runtime (T0) | <10 min | <20 min |
| Regression alerts resolved <24h | 100% | 100% |
| A100‑hours spent | ~150 | ~600 |

---

## 9. Risks

| Risk | Mitigation |
|---|---|
| GPU cost | T0 everywhere, T2/T3 only weekly; spot instances; cap steps |
| Dataset licensing/download | use public permissive datasets; cache; offer tiny synthetic fallbacks |
| Benchmark flakiness | 3 seeds + tolerance thresholds; fixed seeds |
| Version drift (torch/timm) | pin in `requirements-*.txt`; store env hash in result JSON |
| Overfitting to small datasets | clearly label `smoke` vs `paper` configs; report both |
