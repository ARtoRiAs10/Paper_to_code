# Deep Residual Learning for Image Recognition

> **Paper:** Deep Residual Learning for Image Recognition (2015)
> **Authors:** ['Kaiming He', 'Xiangyu Zhang', 'Shaoqing Ren', 'Jian Sun']
> **Venue:** CVPR
> **arXiv:** [1512.03385](https://arxiv.org/abs/1512.03385)
>
> **Pivotal shift:** Enabled training of 100+ layer networks via residual connections with identity shortcuts
>
> **Keywords:** ['cnn', 'resnet', 'residual', 'skip-connections', 'imagenet']

---

## 📋 Overview

Implementation of Deep Residual Learning for Image Recognition (2015).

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

Results are saved to `benchmarks/results/03_cnn/resnet/`.

---

## 📝 Citation

```bibtex
@article{{SLUG}2015,
  title={Deep Residual Learning for Image Recognition},
  author={He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian},
  journal={CVPR},
  year={2015}
}
```

---

## 📄 License

MIT — see [LICENSE](../../../../LICENSE) for details.

---

## 🔗 Links

- Original paper: https://arxiv.org/abs/1512.03385
- Official code (if any): N/A
- This implementation: `paper_implementations/03_cnn/resnet/`