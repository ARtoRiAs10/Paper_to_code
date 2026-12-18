# Paper Implementation Template Guide

This document describes the standard structure and conventions for every paper implementation in `paper_implementations/`.

---

## 📂 Directory Structure

```
paper_implementations/<field>/<paper-slug>/
├── paper.yaml          # REQUIRED: Structured metadata
├── README.md           # REQUIRED: Human-readable overview
├── config.py           # REQUIRED: Dataclass configs (smoke/dev/paper)
├── model.py            # REQUIRED: Core model implementation
├── train.py            # REQUIRED: Training loop
├── eval.py             # REQUIRED: Evaluation script
├── inference.py        # REQUIRED: Inference/demo script
├── test_model.py       # REQUIRED: Unit tests
├── benchmark.py        # REQUIRED: Performance benchmarking
├── requirements.txt    # OPTIONAL: Paper-specific deps
└── __init__.py         # REQUIRED: Package exports + metadata
```

---

## 📄 paper.yaml — Metadata Schema

```yaml
paper:
  title: "Exact Paper Title"
  authors: ["First Last", "First Last"]
  year: 2024
  venue: "NeurIPS / ICML / CVPR / arXiv"
  arxiv: "2401.12345"           # or DOI
  doi: "10.xxxx/xxxxxx"         # optional
  pivotal_shift: "One sentence on why this paper changed the field"
  keywords: [field, subfield, technique, application]

implementation:
  framework: "pytorch"          # pytorch | jax | tensorflow | numpy
  status: "complete"            # complete | partial | stub | planned
  verified: false               # paper-reproduction metrics verified?
  smoke_minutes: 1              # smoke config runtime on CPU
  paper_reproduction: false     # does paper config match reported metrics?

license: "MIT"                  # or Apache-2.0, BSD-3-Clause
```

### Field Values

| Field | Options |
|-------|---------|
| `framework` | `pytorch` (preferred), `jax`, `tensorflow`, `numpy` |
| `status` | `complete` (all files, tests pass, benchmarks), `partial` (core works, some gaps), `stub` (scaffold only), `planned` (issue only) |
| `verified` | `true` only after `verify_reproducibility.py` passes for paper config |
| `paper_reproduction` | `true` only if paper metrics reproduced within ±2% |

---

## 📖 README.md — Required Sections

```markdown
# Paper Title

> **Paper:** Title (Year)
> **Authors:** Author One, Author Two
> **Venue:** Conference/Journal
> **arXiv:** [xxxx.xxxxx](https://arxiv.org/abs/xxxx.xxxxx)
> **Pivotal shift:** Why this matters

## Overview
- Key contribution 1
- Key contribution 2

## Quick Start
```bash
# Install
pip install -r requirements.txt
pip install -r ../../../requirements-torch.txt  # if needed

# Smoke test
python test_model.py
python train.py --config smoke

# Train
python train.py --config paper

# Evaluate
python eval.py --checkpoint checkpoints/best.pt
```

## Results
| Config | Dataset | Metric | Value | Paper | Status |
|--------|---------|--------|-------|-------|--------|

## Architecture
Description + diagram

## Configuration
Explain configs

## Testing
```bash
pytest test_model.py -v
```

## Benchmarking
```bash
python benchmark.py --config paper
```

## Citation
```bibtex
@article{...}
```

## License
MIT — see LICENSE
```

---

## ⚙️ config.py — Config Dataclasses

### Base `Config` Class

```python
@dataclass
class Config:
    # Identity
    name: str = "smoke"
    seed: int = 42

    # Hardware
    device: str = "cpu"              # cpu | cuda | mps
    dtype: str = "float32"           # float32 | float16 | bfloat16
    compile: bool = False

    # Data
    dataset: str = "synthetic"
    data_dir: str = "./data"
    batch_size: int = 32
    num_workers: int = 0
    pin_memory: bool = False

    # Training
    epochs: int = 1
    lr: float = 1e-3
    weight_decay: float = 0.0
    optimizer: str = "adamw"         # adamw | sgd | adam
    scheduler: str = "none"          # cosine | step | none
    warmup_epochs: int = 0
    grad_clip: float = 0.0
    mixed_precision: bool = False

    # Logging
    log_interval: int = 10
    eval_interval: int = 1
    save_interval: int = 1
    checkpoint_dir: str = "./checkpoints"
    use_wandb: bool = False
    wandb_project: str = "paper-to-code"

    # Reproducibility
    deterministic: bool = True
    benchmark: bool = False

    # Model-specific (extend in subclass or via model_kwargs)
    model_kwargs: Dict[str, Any] = field(default_factory=dict)
```

### Predefined Configs

```python
CONFIGS = {
    "smoke": Config(
        name="smoke",
        device="cpu",
        batch_size=16,
        epochs=1,
        log_interval=5,
    ),
    "dev": Config(
        name="dev",
        device="cuda" if torch.cuda.is_available() else "cpu",
        batch_size=32,
        epochs=5,
        mixed_precision=True,
    ),
    "paper": Config(
        name="paper",
        device="cuda",
        batch_size=256,
        epochs=100,
        mixed_precision=True,
        compile=True,
        use_wandb=True,
    ),
}
```

### Model-Specific Configs

Add to `model_kwargs`:

```python
"paper": Config(
    ...
    model_kwargs={
        "dim": 512,
        "num_layers": 6,
        "num_heads": 8,
        "num_classes": 1000,
        "dropout": 0.1,
    }
)
```

---

## 🏗️ model.py — Implementation Standards

### Class Structure

```python
class ModelName(nn.Module):
    """
    Paper Title — Year

    Reference: arXiv:xxxx.xxxxx

    Paper section mapping:
    - Section 3.1: Component A (self.component_a)
    - Section 3.2: Component B (self.component_b)
    """

    def __init__(self, config: Config):
        super().__init__()
        self.config = config

        # Extract hyperparameters
        dim = config.model_kwargs.get("dim", 512)
        num_layers = config.model_kwargs.get("num_layers", 6)

        # Define layers with clear names matching paper
        self.embedding = nn.Embedding(...)
        self.layers = nn.ModuleList([...])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Match paper initialization if specified."""
        ...

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len) or (batch, channels, H, W) etc.

        Returns:
            logits: (batch, num_classes) or (batch, seq_len, vocab)
        """
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return self.head(x)

    def get_num_params(self, non_embedding=True):
        ...
```

### Required Methods

| Method | Purpose |
|--------|---------|
| `__init__(config)` | Build model from config |
| `forward(x)` | Forward pass |
| `get_num_params()` | Parameter count |
| `from_pretrained()` | Classmethod to load checkpoint |
| `_init_weights()` | Weight initialization |

### Conventions

- **No hardcoded hyperparameters** — all from `config.model_kwargs`
- **Section comments** — map code to paper sections
- **Type hints** — all public methods
- **Docstrings** — Google/NumPy style
- **From-scratch** — implement core layers, don't just wrap HF/timm (unless paper is about using them)

---

## 🏃 train.py — Training Loop

### Required Features

```python
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=["smoke", "dev", "paper"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--resume", type=str)
    args = parser.parse_args()

    config = get_config(args.config)
    # ... override from args ...

    # Reproducibility
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)

    # Data
    train_loader, val_loader, test_loader = get_dataloaders(config)

    # Model
    model = build_model(config).to(device)

    # Optimizer / Scheduler / Loss
    optimizer = ...
    scheduler = ...
    criterion = ...

    # Optional: torch.compile
    if config.compile:
        model = torch.compile(model)

    # Optional: WandB
    if config.use_wandb:
        wandb.init(...)
        wandb.watch(model)

    # Training loop
    for epoch in range(config.epochs):
        train_one_epoch(...)
        if epoch % config.eval_interval == 0:
            val_loss, val_acc = evaluate(...)
            # Checkpoint best
            if val_acc > best_acc:
                save_checkpoint(...)

    # Final test eval
    test_loss, test_acc = evaluate(test_loader, ...)
```

### `get_dataloaders(config)` — Implement Per Paper

```python
def get_dataloaders(config):
    if config.dataset == "cifar10":
        transform = ...
        train_ds = datasets.CIFAR10(...)
        val_ds = datasets.CIFAR10(...)
    elif config.dataset == "wikitext2":
        ...
    # Return DataLoaders
    return train_loader, val_loader, test_loader
```

---

## ✅ test_model.py — Test Suite

### Required Test Classes

```python
class TestModelBasics:
    def test_model_instantiation(self, model): ...
    def test_parameter_count(self, model): ...
    def test_model_on_cpu(self, model): ...

class TestForwardPass:
    def test_forward_shape(self, model, config, device): ...
    def test_forward_dtype(self, model, config, device): ...
    def test_forward_no_nan(self, model, config, device): ...

class TestTrainingBasics:
    def test_backward_pass(self, model, config, device): ...
    def test_optimizer_step(self, model, config, device): ...

class TestDeterminism:
    def test_deterministic_forward(self, config, device): ...
    def test_deterministic_training_step(self, config, device): ...

class TestOverfitOneBatch:
    def test_overfit_one_batch(self, config, device): ...

class TestModelIO:
    def test_save_load_checkpoint(self, model, config, device, tmp_path): ...
```

### Fixtures

```python
@pytest.fixture(scope="module")
def smoke_config() -> Config:
    return get_config("smoke")

@pytest.fixture(scope="module")
def model(smoke_config) -> ModelName:
    torch.manual_seed(smoke_config.seed)
    return build_model(smoke_config)

@pytest.fixture(scope="module")
def device(smoke_config) -> torch.device:
    return torch.device(smoke_config.device)
```

---

## 📊 benchmark.py — Performance Measurement

### Required Measurements

```python
def run_benchmark(config, runs=100, duration_sec=5.0):
    return {
        "config": config.name,
        "device": config.device,
        "input_shape": [...],
        "params": count_parameters(model),
        "flops_g": count_flops(model, input_shape, device),
        "latency": measure_latency(model, input_shape, device, runs),
        "throughput_samples_per_sec": measure_throughput(...),
        "peak_memory_mb": measure_peak_memory(...),
    }
```

### Latency Stats

```python
{
    "mean_ms": ..., "median_ms": ..., "std_ms": ...,
    "min_ms": ..., "max_ms": ..., "p95_ms": ..., "p99_ms": ...
}
```

### CLI

```bash
python benchmark.py --config paper --device cuda --runs 200 --output results.json
```

---

## 🔌 inference.py — Demo Script

```bash
python inference.py --checkpoint checkpoints/best.pt --input "example"
python inference.py --checkpoint checkpoints/best.pt  # interactive
```

Implement:
- `preprocess_input()` — raw input → model tensor
- `postprocess_output()` — model output → human readable

---

## 📦 __init__.py — Package Exports

```python
from .config import Config, get_config, CONFIGS
from .model import ModelName, build_model

__version__ = "0.1.0"
__all__ = ["Config", "get_config", "CONFIGS", "ModelName", "build_model"]

PAPER_METADATA = {
    "title": "...",
    "authors": [...],
    "year": 2024,
    "venue": "...",
    "arxiv": "...",
    "pivotal_shift": "...",
    "keywords": [...],
}
```

---

## ✅ Checklist Before PR

- [ ] `paper.yaml` complete and valid YAML
- [ ] `README.md` filled with real content (not template placeholders)
- [ ] `config.py` has smoke/dev/paper configs with real hyperparameters
- [ ] `model.py` implements the paper's core architecture
- [ ] `train.py` loads real dataset and trains
- [ ] `eval.py` computes correct metrics
- [ ] `inference.py` works for demo
- [ ] `test_model.py` all tests pass (`pytest test_model.py -v`)
- [ ] `benchmark.py` runs and outputs JSON
- [ ] `make smoke` passes from repo root
- [ ] `python scripts/verify_reproducibility.py --paper <field>/<slug>` passes
- [ ] No large files committed (checkpoints, data, weights)
- [ ] `requirements.txt` only has paper-specific extras

---

## 🎯 Quality Bar

| Level | Criteria |
|-------|----------|
| **Stub** | Scaffold only, `status: stub` |
| **Partial** | Model works, some tests pass, `status: partial` |
| **Complete** | All tests pass, benchmarks recorded, `status: complete`, `verified: true` |
| **Reproduced** | `paper_reproduction: true`, metrics within ±2% of paper |

---

*Template version: 1.0 — Update `paper_implementations/_template/` to change globally.*