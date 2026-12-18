# Long Short-Term Memory

> **Paper:** Long Short-Term Memory (1997)
> **Authors:** ['Sepp Hochreiter', 'Jürgen Schmidhuber']
> **Venue:** Neural Computation
> **arXiv:** [](https://arxiv.org/abs/)
>
> **Pivotal shift:** Introduced gated memory cells enabling learning of long-range dependencies in sequences
>
> **Keywords:** ['rnn', 'lstm', 'gated-recurrent', 'long-range-dependencies', 'sequences']

---

## 📋 Overview

Implementation of Long Short-Term Memory (1997).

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
| paper | TODO | accuracy | TBD | TBD | 🔄 pending |

*Run `python benchmark.py` to populate.*

---

## 🏗️ Architecture

TODO: Add architecture description.

```
# Model structure (from model.py)
```
# Model diagram
```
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

Results are saved to `benchmarks/results/02_deep_learning_foundations/lstm/`.

---

## 📝 Citation

```bibtex
@article{{SLUG}1997,
  title={Long Short-Term Memory},
  author={Hochreiter, Sepp and Schmidhuber, Jürgen},
  journal={Neural Computation},
  year={1997}
}
```

---

## 📄 License

MIT — see [LICENSE](../../../../LICENSE) for details.

---

## 🔗 Links

- Original paper: https://arxiv.org/abs/
- Official code (if any): N/A
- This implementation: `paper_implementations/02_deep_learning_foundations/lstm/`