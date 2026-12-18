# {{TITLE}}

> **Paper:** {{TITLE}} ({{YEAR}})
> **Authors:** {{AUTHORS}}
> **Venue:** {{VENUE}}
> **arXiv:** [{{ARXIV}}](https://arxiv.org/abs/{{ARXIV}})
>
> **Pivotal shift:** {{PIVOTAL_SHIFT}}
>
> **Keywords:** {{KEYWORDS}}

---

## 📋 Overview

{{DESCRIPTION}}

### Key Contributions
- Contribution 1
- Contribution 2
- Contribution 3

---

## 🚀 Quick Start

### Installation
```bash
# Core dependencies
pip install -r requirements.txt

# PyTorch (if needed)
pip install -r ../../requirements-torch.txt
```

### Run Smoke Test (CPU, < 1 min)
```bash
python test_model.py
# or
python train.py --config smoke
```

### Train on Benchmark Dataset
```bash
# Example: CIFAR-10 for CNNs, WikiText-2 for LMs, Cora for GNNs
python train.py --config paper
```

### Evaluate
```bash
python eval.py --checkpoint checkpoints/best.pt
```

---

## 📊 Results

| Config | Dataset | Metric | Value | Paper Reported | Status |
|--------|---------|--------|-------|----------------|--------|
| smoke | synthetic | accuracy | — | — | ✅ passes |
| paper | {{DATASET}} | {{METRIC}} | TBD | {{PAPER_VALUE}} | 🔄 pending |

*Run `python benchmark.py` to populate.*

---

## 🏗️ Architecture

{{ARCHITECTURE_DESCRIPTION}}

```
# Model structure (from model.py)
{{MODEL_DIAGRAM}}
```

---

## ⚙️ Configuration

See `config.py` for all configs:
- `smoke`: Tiny model, 1 epoch, synthetic data — CI smoke test
- `paper`: Full reproduction config — matches paper setup

```python
from config import CONFIGS
cfg = CONFIGS["paper"]  # or "smoke"
```

---

## 🧪 Testing

```bash
# Unit tests (shapes, gradients, overfit-one-batch, determinism)
pytest test_model.py -v

# Or run directly
python test_model.py
```

---

## 📈 Benchmarking

```bash
# Params, FLOPs, throughput, memory
python benchmark.py --config paper
```

Results are saved to `benchmarks/results/{{FIELD}}/{{SLUG}}/`.

---

## 📝 Citation

```bibtex
@article{{SLUG}{{YEAR}},
  title={{{TITLE}}},
  author={{{AUTHORS_BIBTEX}}},
  journal={{{VENUE}}},
  year={{{YEAR}}}
}
```

---

## 📄 License

{{LICENSE}} — see [LICENSE](../../../../LICENSE) for details.

---

## 🔗 Links

- Original paper: https://arxiv.org/abs/{{ARXIV}}
- Official code (if any): {{OFFICIAL_CODE}}
- This implementation: `paper_implementations/{{FIELD}}/{{SLUG}}/`