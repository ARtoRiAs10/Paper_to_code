# Implementation Plan — Paper-to-Code

Companion to `IMPROVEMENT_PLAN.md` and `BENCHMARK_ROADMAP.md`. This file defines **how** work gets done:
migration steps, sprint breakdown, repository conventions, testing, CI, and PR workflow.

---

## 1. Execution Principles

1. **Migrate, don't break.** Existing paths keep a thin shim until all imports are updated.
2. **Template first.** No paper is added without the standard folder layout and `paper.yaml`.
3. **Smoke test or it doesn't exist.** Every implementation runs on CPU in `smoke` config.
4. **Small PRs.** One paper or one infra change per PR; ≤ ~500 LOC of new code per PR.
5. **PyTorch primary** for DL; NumPy for from-scratch teaching versions; HF/timm only as reference/weight loaders — never the core implementation being taught.
6. **Reproduce or label.** `paper.yaml` must state `paper_reproduction: true|false` honestly.

---

## 2. Repository Migration Plan

### 2.1 Target mapping of existing content
| Old path | New path | Action |
|---|---|---|
| `ml_research_paper/Classic paper/Ada_Boost` | `paper_implementations/01_classic_ml/adaboost` | `git mv`, add metadata |
| `.../Backpropagation` | `.../01_classic_ml/backpropagation` | `git mv` |
| `.../Gradient-Boost-Machine` | `.../01_classic_ml/gradient_boosting` | `git mv` |
| `.../SVM` | `.../01_classic_ml/svm` | `git mv` |
| `.../The Perceptron_ A_Probabilistic` | `.../01_classic_ml/perceptron` | `git mv` |
| `Deep_Learning/LeNet` | `.../03_cnn/lenet` | `git mv` |
| `Deep_Learning/ImageNet` (AlexNet) | `.../03_cnn/alexnet` | `git mv` |
| `Deep_Learning/Dropout` | `.../02_deep_learning_foundations/dropout` | `git mv` |
| `Deep_Learning/Batch_Normalization` | `.../02_deep_learning_foundations/batchnorm` | `git mv` |
| `Deep_Learning/Attention_is_all_you_Need` | `.../05_transformers_llm/transformer` | `git mv`, fix imports |
| `Ensemble/Random_forest` | `.../01_classic_ml/random_forest` | `git mv` |
| `Ensemble/LDA` | `.../01_classic_ml/lda` | `git mv` |
| `Generative_model/GAN` | `.../07_generative_models/gan` | `git mv`, **fix truncated file** |
| `NLP/Word Representations` | `.../08_self_supervised/word2vec` | `git mv` |
| `NLP/BERT` | `.../05_transformers_llm/bert` | `git mv`, complete |
| `RL/Q_Learning` | `.../10_reinforcement_learning/value_based/q_learning` | `git mv` |
| `RL/Playing_Atari` | `.../10_reinforcement_learning/value_based/dqn` | `git mv`, **complete training loop** |
| `RL/PPOA` | `.../10_reinforcement_learning/policy_gradient/ppo` | `git mv`, complete |
| `RLT/REINFORCE.py` | `.../10_reinforcement_learning/policy_gradient/reinforce` | `git mv` |
| `T&A/...Bias/Variance` | `.../17_theory_analysis/bias_variance` | `git mv` |
| `T&A/The Lack of A Priori...` | `.../17_theory_analysis/no_free_lunch` | `git mv` |
| `Trading/*` | `.../16_rl_trading/` | `git mv` + populate |

### 2.2 Migration commands (Phase 0)
```bash
git checkout -b chore/repo-restructure
mkdir -p paper_implementations/{01_classic_ml,...,17_theory_analysis}
git mv "ml_research_paper/Classic paper/Ada_Boost" paper_implementations/01_classic_ml/adaboost
# ... repeat per mapping table ...
# keep compatibility shim:
printf 'from paper_implementations... import *\n' > old_path/__init__.py
```
After one release, remove `ml_research_paper/`.

### 2.3 Broken files to fix immediately
| File | Problem | Fix |
|---|---|---|
| `Generative_model/GAN/.../GAN_tf.py` | Truncated mid‑class; missing data load | Complete or rewrite in PyTorch (preferred) |
| `RL/Q_Learning/DQN.py` | Training loop is only a comment | Implement replay sampling, target net, loss, optimizer |
| `Attention.../transformer.py` | Imports `from masks import ...` but file is `mask.py` | Fix import; run smoke test |
| `NLP/BERT/*` | Check `config.py`/`model.py` completeness | Add pretrain/eval smoke test |
| `requirements.txt` | Only classic ML + trading SDKs | Split into core/dev/torch/gnn/rl groups |
| `RLT/REINFORCE.py` | In wrong folder, no metadata | Migrate + add `paper.yaml` |

---

## 3. Standard Paper Template

`_template/` files to create:

```
_template/
├── paper.yaml
├── README.md.jinja
├── config.py           # dataclass Config + get_config(name)
├── model.py            # nn.Module / from-scratch class
├── train.py            # argparse -> config -> train loop -> checkpoint
├── eval.py             # load checkpoint -> metric
├── inference.py        # single example demo
├── test_model.py       # shapes, forward, overfit-one-batch, determinism
├── benchmark.py        # params/FLOPs/throughput/latency
└── requirements.txt
```

### `config.py` pattern
```python
from dataclasses import dataclass

@dataclass
class Config:
    name: str = "smoke"          # smoke | cifar | paper
    seed: int = 42
    device: str = "cpu"
    batch_size: int = 32
    epochs: int = 1
    lr: float = 1e-3
    # model dims ...

CONFIGS = {
    "smoke": Config(),
    "cifar": Config(name="cifar", batch_size=128, epochs=100),
    "paper": Config(name="paper", batch_size=256, epochs=90, device="cuda"),
}
```

### `test_model.py` pattern
```python
def test_forward_shape():
    m = Model(Config())
    y = m(torch.randn(2, 3, 32, 32))
    assert y.shape == (2, 10)

def test_overfit_one_batch():
    # loss must drop below threshold in <= 50 steps
    ...

def test_deterministic():
    torch.manual_seed(0)
    a = Model(Config()).eval()
    torch.manual_seed(0)
    b = Model(Config()).eval()
    x = torch.randn(2, 3, 32, 32)
    assert torch.allclose(a(x), b(x))
```

### `scripts/new_paper.py`
```bash
python scripts/new_paper.py --field 03_cnn --slug resnet \
  --title "Deep Residual Learning for Image Recognition" --year 2015
```
Copies `_template/`, fills `paper.yaml`, creates folder under `paper_implementations/`.

---

## 4. Sprint Plan (2‑week sprints)

### Sprint 0 — Bootstrap (Week 1–2)
- [ ] `git mv` migration + shims; fix 3 broken files.
- [ ] Add `pyproject.toml`, split requirements, `.gitignore`, `Makefile`, pre-commit, CI.
- [ ] Create `_template/`, `scripts/new_paper.py`, `scripts/smoke_test_all.py`.
- [ ] Add `docs/CONTRIBUTING.md`, `docs/PAPER_TEMPLATE.md`.
- [ ] **Exit criteria:** `make lint && make test` passes; every moved folder has `paper.yaml`; 3 fixed files pass smoke tests.

### Sprint 1 — CNN Core (Weeks 3–4)
- Implement: **VGG, ResNet, Inception, DenseNet, MobileNetV2, U‑Net**.
- Add CIFAR‑10 training for VGG/ResNet; ImageNet config stub.
- **Exit:** 6 papers, each passes shape/overfit/determinism tests; benchmark rows recorded.

### Sprint 2 — DL Foundations + RNN (Weeks 5–6)
- Implement: **LSTM, GRU, Adam/AdamW, He/Xavier init, LayerNorm/RMSNorm**.
- Implement: **Seq2Seq, Bahdanau attention, Transformer‑XL, Performer**.
- **Exit:** 8 papers; LSTM/GRU pass char‑level copy task; attention gradient check.

### Sprint 3 — Transformers, LLM & Agentic (Weeks 7–8)
- Complete Transformer, BERT, add **GPT‑mini, LLaMA block, LoRA, RLHF/DPO, RAG, CoT, ReAct, Reflexion**.
- **Exit:** tiny GPT trains on char corpus; LoRA reduces trainable params; ReAct tool loop test with mock tools.

### Sprint 4 — Generative + SSL (Weeks 9–10)
- **VAE, VQ‑VAE, DDPM, DDIM, Latent Diffusion, DiT, DCGAN, WGAN‑GP, StyleGAN‑min**.
- **SimCLR, MoCo, BYOL, DINO, CLIP, MAE**.
- **Exit:** DDPM trains on MNIST/FashionMNIST and samples; CLIP retrieval test on tiny image‑text pairs.

### Sprint 5 — Vision Transformers + Efficient (Weeks 11–12)
- **ViT, DeiT, Swin, DINOv2, ConvNeXt**.
- **KD, pruning, QAT/PTQ, LoRA/QLoRA, speculative decoding**.
- **Exit:** ViT/DeiT CIFAR‑10 training; KD student beats baseline at same param count.

### Sprint 6 — GNN Core (Weeks 13–14)
- **DeepWalk, node2vec, GCN, GraphSAGE, GAT, GIN, MPNN, Graphormer, HGT, TGN, DiGress, EGNN**.
- Add Cora/PubMed/OGB loaders + WL‑test utility.
- **Exit:** GCN/GAT/GraphSAGE reach competitive Cora accuracy; 1‑WL checker test passes.

### Sprint 7 — RL & Adversarial (Weeks 15–16)
- **DQN suite (Double, Dueling, PER, Rainbow), A3C, PPO complete, SAC, TD3, AlphaZero, Decision Transformer, MuZero skeleton**.
- **FGSM, PGD, C&W, AutoAttack, TRADES, randomized smoothing**.
- **Exit:** CartPole PPO/DQN learns (>100 reward); PGD attack reduces accuracy as expected; TRADES trains.

### Sprint 8 — Multimodal, Speech, TS, Theory (Weeks 17–18)
- **BLIP‑2, LLaVA, SAM, Whisper, ImageBind** (feature distill / small configs).
- **Whisper, wav2vec2, WaveNet**, TS models (N‑BEATS, PatchTST, Informer, TFT).
- Theory: **double descent, scaling laws, grokking** plots.
- **Exit:** all papers have smoke configs; docs updated.

### Sprint 9 — Hardening & Release (Weeks 19–20)
- Raise coverage ≥ 90%; nightly smoke test green; benchmark dashboard; docs site.
- Tag `v1.0`; release notes.

---

## 5. Testing & CI Details

### Test layers
| Layer | Scope | Runtime | Trigger |
|---|---|---|---|
| Unit | one model: shapes, overfit, determinism | <10 s each | every PR |
| Integration | data loader + train 1 step + eval | <60 s | every PR |
| Smoke-all | import + forward for all papers | <15 min | nightly |
| Benchmark | full config metrics | hours | weekly/nightly GPU |
| Reproducibility | paper metric vs reported | days | monthly / release |

### GitHub Actions `ci.yml`
```yaml
name: ci
on: [push, pull_request]
jobs:
  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: '3.11'}
      - run: pip install -r requirements-dev.txt
      - run: ruff check .
      - run: black --check .
      - run: mypy paper_implementations || true
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: '3.11'}
      - run: pip install -e ".[dev,classic]"
      - run: pytest tests/unit -q --maxfail=1
  smoke:
    if: github.event_name == 'push'
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: pip install -e ".[dev,torch,classic]"
      - run: python scripts/smoke_test_all.py --field classic_ml,cnn
```
(Heavy torch/GNN groups run in a nightly workflow with cached wheels.)

### Makefile targets
```make
install:        pip install -e ".[dev,classic]"
install-torch:  pip install -e ".[dev,torch]"
lint:           ruff check . && black --check .
test:           pytest tests/unit -q
smoke:          python scripts/smoke_test_all.py
bench:          python scripts/run_benchmarks.py --all
new:            python scripts/new_paper.py $(ARGS)
```

---

## 6. PR Workflow & Definition of Done

### PR checklist (enforced in template)
- [ ] Folder follows `_template/` layout.
- [ ] `paper.yaml` complete (title, authors, year, venue, arxiv, status).
- [ ] `README.md` cites paper + explains key idea + run commands.
- [ ] `test_model.py` passes locally (`pytest path -q`).
- [ ] Smoke config runs on CPU in <1 min.
- [ ] `docs/BENCHMARKS.md` row added (or benchmark script produces it).
- [ ] No large checkpoints/binaries committed (weights downloaded via script).
- [ ] `ruff` + `black` clean.

### Definition of Done for a paper
1. Implements the **core contribution** faithfully, explained against paper sections.
2. Passes shape, gradient/overfit, and determinism tests.
3. Has working `smoke`, and optionally `paper`, config.
4. Reports params/FLOPs/accuracy on at least one benchmark dataset.
5. Documented in README + `paper.yaml`; linked in top-level index.

### Branch / commit conventions
- Branch: `feat/<field>/<paper>`, `fix/<area>`, `chore/<area>`, `docs/<area>`.
- Commits: Conventional Commits (`feat(cnn): add ResNet`).
- Labels: `paper`, `infra`, `bug`, `benchmark`, `good first issue`.

---

## 7. First 20 Implementations (ordered by impact/effort)

| # | Paper | Field | Why first |
|---|---|---|---|
| 1 | ResNet | CNN | Highest relevance, simple, teaches residuals |
| 2 | LSTM | RNN | Foundational gating; pure PyTorch |
| 3 | VGG | CNN | Simple depth baseline |
| 4 | Adam / AdamW | Foundations | Unblocks all training loops |
| 5 | Seq2Seq + Bahdanau attention | RNN | Bridge to Transformers |
| 6 | Transformer (complete) | LLM | Already partial; fix + finish |
| 7 | GPT‑mini | LLM | Autoregressive blueprint |
| 8 | BERT (complete) | LLM | Already partial |
| 9 | VAE | Generative | Gateway to diffusion |
| 10 | DDPM | Generative | Pivotal modern generative model |
| 11 | GAN/DCGAN | Generative | Fix existing + clean baseline |
| 12 | CLIP | Multimodal/SSL | Pivotal vision‑language |
| 13 | ViT | Vision Transformer | Bridge CNN↔Transformer |
| 14 | GCN | GNN | Seminal graph convolution |
| 15 | GAT | GNN | Attention on graphs |
| 16 | GraphSAGE | GNN | Inductive graph learning |
| 17 | DQN (complete) | RL | Fix existing + Atari/CartPole |
| 18 | PPO (complete) | RL | Default RL algorithm |
| 19 | FGSM + PGD | Adversarial | Core adversarial concepts |
| 20 | LoRA | Efficient | High practical impact for LLMs |

---

## 8. Timeline & Staffing

| Sprint | Weeks | Focus | Est. effort (dev‑weeks) |
|---|---|---|---|
| 0 | 1–2 | Infra + migration | 2 |
| 1 | 3–4 | CNN core | 3 |
| 2 | 5–6 | DL foundations + RNN | 3 |
| 3 | 7–8 | Transformers / LLM / agentic | 4 |
| 4 | 9–10 | Generative + SSL | 4 |
| 5 | 11–12 | ViT + efficient | 3 |
| 6 | 13–14 | GNN | 4 |
| 7 | 15–16 | RL + adversarial | 4 |
| 8 | 17–18 | Multimodal / speech / TS / theory | 4 |
| 9 | 19–20 | Hardening + release | 2 |

**Total:** ~33 dev‑weeks ≈ 3 core contributors over 5 months, or 1 full‑time maintainer over ~8 months.
