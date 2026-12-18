# Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation

> **Paper:** Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation (2014)
> **Authors:** ['Kyunghyun Cho', 'Bart van Merriënboer', 'Caglar Gulcehre', 'Dzmitry Bahdanau', 'Fethi Bougares', 'Holger Schwenk', 'Yoshua Bengio']
> **Venue:** EMNLP
> **arXiv:** [1406.1078](https://arxiv.org/abs/1406.1078)
>
> **Pivotal shift:** Introduced GRU - simplified gated recurrent unit with fewer parameters than LSTM but comparable performance
>
> **Keywords:** ['rnn', 'gru', 'gated-recurrent', 'encoder-decoder', 'translation']

---

## 📋 Overview

Implementation of Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation (2014).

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

Results are saved to `benchmarks/results/02_deep_learning_foundations/gru/`.

---

## 📝 Citation

```bibtex
@article{{SLUG}2014,
  title={Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation},
  author={Cho, Kyunghyun and Merriënboer, Bart van and Gulcehre, Caglar and Bahdanau, Dzmitry and Bougares, Fethi and Schwenk, Holger and Bengio, Yoshua},
  journal={EMNLP},
  year={2014}
}
```

---

## 📄 License

MIT — see [LICENSE](../../../../LICENSE) for details.

---

## 🔗 Links

- Original paper: https://arxiv.org/abs/1406.1078
- Official code (if any): N/A
- This implementation: `paper_implementations/02_deep_learning_foundations/gru/`