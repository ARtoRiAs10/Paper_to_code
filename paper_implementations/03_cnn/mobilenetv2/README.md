# MobileNetV2: Inverted Residuals and Linear Bottlenecks

> **Paper:** MobileNetV2: Inverted Residuals and Linear Bottlenecks (2018)
> **Authors:** ['Mark Sandler', 'Andrew Howard', 'Menglong Zhu', 'Andrey Zhmoginov', 'Liang-Chieh Chen']
> **Venue:** CVPR
> **arXiv:** [1801.04381](https://arxiv.org/abs/1801.04381)
>
> **Pivotal shift:** Inverted residuals with linear bottlenecks; efficient mobile architecture with depthwise separable convolutions
>
> **Keywords:** ['cnn', 'mobilenetv2', 'depthwise-separable', 'inverted-residuals', 'mobile']

---

## 📋 Overview

Implementation of MobileNetV2: Inverted Residuals and Linear Bottlenecks (2018).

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

Results are saved to `benchmarks/results/03_cnn/mobilenetv2/`.

---

## 📝 Citation

```bibtex
@article{{SLUG}2018,
  title={MobileNetV2: Inverted Residuals and Linear Bottlenecks},
  author={Sandler, Mark and Howard, Andrew and Zhu, Menglong and Zhmoginov, Andrey and Chen, Liang-Chieh},
  journal={CVPR},
  year={2018}
}
```

---

## 📄 License

MIT — see [LICENSE](../../../../LICENSE) for details.

---

## 🔗 Links

- Original paper: https://arxiv.org/abs/1801.04381
- Official code (if any): N/A
- This implementation: `paper_implementations/03_cnn/mobilenetv2/`