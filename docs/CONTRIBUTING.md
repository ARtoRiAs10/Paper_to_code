# Contributing to Paper-to-Code

Thank you for contributing! This guide covers everything you need to add a new paper implementation or improve existing ones.

---

## 🎯 Ways to Contribute

| Type | Description | Effort |
|------|-------------|--------|
| **New Paper** | Implement a paper from scratch | High |
| **Complete Partial** | Finish an incomplete implementation | Medium |
| **Fix Bug** | Correct a bug in existing code | Low–Medium |
| **Benchmark** | Add/run benchmarks for a paper | Medium |
| **Docs** | Improve README, add tutorials | Low |
| **Infra** | CI, tooling, templates | Medium |

---

## 📋 Before You Start

1. **Check existing issues** — search for the paper title or field
2. **Open an issue** — propose the paper with:
   - Paper title, authors, year, venue, arXiv/DOI
   - Why it's pivotal (one sentence)
   - Which field/subfield it belongs to
   - Any official/reference code links
3. **Wait for triage** — maintainers will label `good first issue`, `paper`, etc.

---

## 🛠️ Development Setup

```bash
# Fork & clone
git clone https://github.com/ARtoRiAs10/Paper_to_code.git
cd Paper_to_code

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dev dependencies
make install-all  # or: pip install -e ".[classic,torch,llm,gnn,rl,generative,benchmark,dev,docs]"

# Install pre-commit hooks
make pre-commit
```

---

## 📁 Adding a New Paper

### 1. Scaffold from Template

```bash
# Basic usage
make new FIELD=03_cnn SLUG=resnet \
  TITLE="Deep Residual Learning for Image Recognition" \
  YEAR=2015 \
  AUTHORS="Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun" \
  VENUE="CVPR" \
  ARXIV="1512.03385" \
  PIVOTAL_SHIFT="Enabled training of 100+ layer networks via residual connections" \
  KEYWORDS="cnn,residual,imagenet"

# For RL papers (with subdirectory)
make new FIELD=10_reinforcement_learning SUBDIR=value_based SLUG=dqn ...
```

This creates:
```
paper_implementations/03_cnn/resnet/
├── paper.yaml
├── README.md
├── config.py
├── model.py
├── train.py
├── eval.py
├── inference.py
├── test_model.py
├── benchmark.py
├── requirements.txt
└── __init__.py
```

### 2. Implement the Model

Edit `model.py`:
- Replace `{{MODEL_CLASS}}` with actual architecture
- Implement `__init__`, `forward`, `_init_weights`
- Add paper-section comments mapping code to paper
- Keep it **clean and readable** — this is for learning

### 3. Configure Training

Edit `config.py`:
- Add model-specific hyperparameters to `Config.model_kwargs`
- Define `smoke`, `dev`, `paper` configs matching paper setup

Edit `train.py`:
- Replace `get_dataloaders()` with actual dataset loading
- Adjust loss function, metrics for your task

### 4. Write Tests

Edit `test_model.py`:
- Tests should pass for your architecture
- Adjust input shapes in `test_forward_shape`
- The overfit-one-batch test must pass (loss drops >50%)

### 5. Run Smoke Tests

```bash
cd paper_implementations/03_cnn/resnet
python test_model.py          # Unit tests
python train.py --config smoke  # Quick training
python benchmark.py --config smoke  # Benchmarks
```

### 6. Verify Reproducibility

```bash
# From repo root
python scripts/verify_reproducibility.py --paper 03_cnn/resnet
```

### 6. Update Documentation

- Fill in `README.md` with actual description, results, citations
- Add benchmark results to `docs/BENCHMARKS.md` (auto-generated via `make bench-smoke`)

---

## ✅ Definition of Done

A paper implementation is **complete** when:

- [ ] `paper.yaml` has all metadata (title, authors, year, venue, arXiv, pivotal_shift, keywords)
- [ ] `model.py` implements the core architecture from the paper
- [ ] `config.py` has `smoke` (CPU <1min), `dev`, and `paper` configs
- [ ] `train.py` runs on the paper's benchmark dataset
- [ ] `test_model.py` passes: import, forward, backward, overfit, determinism
- [ ] `benchmark.py` reports params, FLOPs, latency, throughput, memory
- [ ] `README.md` has overview, run commands, results table, citation
- [ ] Smoke test passes in CI
- [ ] Benchmark results recorded (at least `smoke` config)

**Paper reproduction** (bonus):
- [ ] `paper` config reproduces reported metrics within ±2%
- [ ] `paper.yaml` has `paper_reproduction: true`
- [ ] Training logs/checkpoints available (or documented how to reproduce)

---

## 🔧 Code Style

We enforce:
- **Ruff** for linting/import sorting (`ruff check --fix .`)
- **Black** for formatting (`black .`)
- **MyPy** for type checking (`mypy paper_implementations`)
- **Conventional Commits**: `feat(cnn): add ResNet`, `fix(rl): dqn replay buffer`

Run all checks:
```bash
make lint
make format
make type-check
```

---

## 🧪 Testing Guidelines

| Test Type | Command | When |
|-----------|---------|------|
| Unit | `pytest tests/unit` | Every PR |
| Smoke | `make smoke` | Every PR (CPU) |
| Integration | `pytest tests/integration` | Weekly |
| Benchmark | `make bench` | Manual / scheduled |
| Reproducibility | `python scripts/verify_reproducibility.py` | Before release |

### Writing Tests

- Put unit tests in `paper_implementations/<field>/<paper>/test_model.py`
- Use `pytest` fixtures for config/model
- Test: shapes, dtypes, NaN check, gradients, overfit, determinism, save/load

---

## 📦 Pull Request Process

1. **Branch**: `feat/<field>/<paper-slug>` or `fix/<area>`
2. **Commits**: Small, logical, conventional messages
3. **PR Description**: Link issue, describe changes, include benchmark results
4. **CI**: All checks must pass (lint, type-check, unit tests, smoke)
5. **Review**: At least one maintainer approval
6. **Merge**: Squash and merge to `main`

### PR Template

```markdown
## Paper
- Title: ...
- arXiv: ...
- Field: ...

## Changes
- [ ] New implementation
- [ ] Completed partial
- [ ] Bug fix
- [ ] Benchmark update
- [ ] Documentation

## Testing
- [ ] `make lint` passes
- [ ] `make test` passes
- [ ] `make smoke` passes
- [ ] Benchmark results (attach or link)

## Results (if applicable)
| Config | Metric | Value | Paper | Δ |
|--------|--------|-------|-------|---|
| smoke | accuracy | 0.XX | N/A | — |
| paper | top-1 | XX.X% | XX.X% | ±X.X% |
```

---

## 🏷️ Issue Labels

| Label | Meaning |
|-------|---------|
| `paper` | New paper implementation request |
| `good first issue` | Suitable for newcomers |
| `benchmark` | Benchmark-related work |
| `bug` | Something broken |
| `docs` | Documentation only |
| `infra` | CI, tooling, templates |
| `help wanted` | Community contribution welcome |
| `pivotal` | Paper that caused major field shift |

---

## 📚 Resources

- [Paper Template](PAPER_TEMPLATE.md) — Detailed template guide
- [Benchmark Roadmap](../BENCHMARK_ROADMAP.md) — Datasets, metrics, hardware
- [Implementation Plan](../IMPLEMENTATION_PLAN.md) — Sprint breakdown
- [Improvement Plan](../IMPROVEMENT_PLAN.md) — Full roadmap

---

## 🤝 Community

- **Discord**: [link TBD]
- **Discussions**: GitHub Discussions tab
- **Office Hours**: Monthly (announced in Discussions)

Questions? Open a Discussion or ask in PR comments!

---

*Thank you for making ML research reproducible!* 🚀