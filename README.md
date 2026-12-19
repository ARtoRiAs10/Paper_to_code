# Paper to Code – Turning Machine‑Learning Research Papers into Ready‑to‑Run Python Implementations 🚀

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/ARtoRiAs10/Paper_to_code/blob/main/LICENSE)  
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)  
[![GitHub stars](https://img.shields.io/github/stars/ARtoRiAs10/Paper_to_code?style=social)](https://github.com/ARtoRiAs10/Paper_to_code/stargazers)  
[![GitHub forks](https://img.shields.io/github/forks/ARtoRiAs10/Paper_to_code?style=social)](https://github.com/ARtoRiAs10/Paper_to_code/network)  

*(No CI badge detected – add one when CI is set up)*  

---


![Paper to Code hero](docs/art/hero.svg)

---

## 🌐 Annotated website, benchmarks & 3D art

This repo ships a **static, labml.ai-style annotated documentation site** plus a
**unified benchmark harness**:

```bash
# Build the static website into ./site
python scripts/build_site.py

# Run benchmarks for all torch implementations (CPU smoke config)
python scripts/benchmark_all.py --runs 10 --write-md docs/BENCHMARKS.md

# Generate 3D benchmark artwork (matplotlib 3D)
python scripts/make_art.py
```

- **`site/index.html`** — searchable grid of all papers, with an interactive
  **Three.js 3D neural-network hero** (falls back to `docs/art/hero.svg`).
- **`site/<field>/<slug>.html`** — per-paper pages with metadata, pivotal shift,
  rendered LaTeX key equations, **annotated code** (numbered source + docstring
  explanation side-by-side), benchmark row, and README.
- **`site/benchmarks.html`** — benchmark table + 3D visualisations
  (`docs/art/benchmarks_3d.png`, `docs/art/benchmarks_3d_bars.png`).
- **`docs/BENCHMARKS.md`** — generated markdown benchmark table (params,
  latency, throughput, peak RSS).
- **`docs/WEBSITE_AND_BENCHMARK_PLAN.md`** — repo audit, plan and conventions.

Artwork lives in **`docs/art/`**: `hero.svg` (isometric 3D neural blocks),
`logo.svg`, `benchmarks_3d.png` (3D model cloud) and `benchmarks_3d_bars.png`
(3D latency bars).

### 🗺️ Next Steps & 🧪 Agentic Lab

A separate [`next_steps/`](next_steps/) folder holds the forward roadmap and
hands-on practice material (mirrored on the website as **Roadmap** and
**Agentic Lab** pages):

- **`next_steps/01_evaluation_plan.md`** — unified evaluation harness design
- **`next_steps/02_agentic_llm_plan.md`** — ReAct, Reflexion, ToT, Toolformer,
  RAG, DPO, KTO, RLHF roadmap
- **`next_steps/03_vision_multimodal_plan.md`** — ViT, CLIP, LLaVA, DDPM, GNN, adversarial next papers
- **`next_steps/04_engineering_plan.md`** — CI, coverage, reproducibility, site upgrades
- **`next_steps/05_exercises_agentic.md`** — learning guide + rubric
- **`next_steps/exercises/agentic/`** — **8 runnable exercises** (CoT+Self-Consistency,
  ReAct, Tree-of-Thoughts, Reflexion, Toolformer, RAG, DPO, GRPO) with
  `README.md`, TODO `exercise.py`, reference `solution.py`, and tests using a
  deterministic mock LLM (CPU only, no API keys)
- **`next_steps/evaluation/eval_harness.py`** — starter task evaluator for the
  agentic exercises + DeepSeekMath GRPO

```bash
# practice exercises
python next_steps/exercises/agentic/run_all.py
python next_steps/exercises/agentic/run_all.py --check-student
# starter evaluation metrics
python next_steps/evaluation/eval_harness.py
```
### 📋 Evaluation

`python scripts/evaluate_all.py` produces `docs/EVALUATION.md` and
`benchmarks/results/eval_summary.json` (agentic task metrics + repository
paper inventory), rendered on the site at `site/evaluation.html`.


The website has **`site/roadmap.html`** (rendered roadmap) and
**`site/exercises.html`** (learning path, per-exercise annotated solution pages
and 7 interactive JS labs: CoT voting, ReAct loop, ToT beam search, Reflexion,
GRPO advantages, DPO loss, RAG retrieval).

---

## 📖 Short description  

**Paper to Code** is a curated collection of reproducible Python implementations of classic and modern machine‑learning research papers.  
Each algorithm is provided as a clean, self‑contained script (or module) that can be dropped into a notebook or a pipeline with a single import.  
The repository is aimed at students, researchers, and engineers who want to **learn by doing** – read the original paper, run the reference code, and start experimenting immediately.  
All implementations rely only on widely‑used libraries such as **NumPy**, **scikit‑learn**, and **XGBoost**, making the codebase lightweight and easy to extend.

---

## ✨ Features  

- **📚 Wide coverage of seminal works** – AdaBoost, Gradient Boosting, Neural‑Network bias‑variance analysis, and many more.  
- **🔄 Multiple reference implementations** – pure‑NumPy, scikit‑learn wrappers, and XGBoost equivalents for the same algorithm, illustrating trade‑offs.  
- **🧩 Modular design** – each paper lives in its own folder with a clear `README`‑style comment header, enabling selective import.  
- **⚡ Minimal dependencies** – only mainstream scientific Python packages; no heavyweight deep‑learning frameworks required for classic papers.  
- **🧪 Built‑in sanity checks** – every script prints accuracy (or other metrics) on a synthetic dataset, serving as a quick sanity test.  
- **🗂️ Organized hierarchy** – papers are grouped by topic (e.g., *Classic paper*, *T&A*), mirroring the structure of a literature review.  
- **🔧 Extensible template** – a ready‑to‑use `AdaBoost` class skeleton that can be subclassed for custom weak learners.  
- **📊 Ready for notebooks** – all scripts are pure Python, making them copy‑paste friendly for Jupyter environments.  

---

## 📋 Table of Contents  

- [Project title](#paper-to-code--turning-machine-learning-research-papers-into-ready-to-run-python-implementations-)
- [Badges](#-badges-row)
- [Short description](#-short-description)
- [Features](#-features)
- [Architecture / How it works](#-architecture--how-it-works)
- [Prerequisites](#-prerequisites)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Configuration](#-configuration)
- [API Reference / Usage](#-api-reference--usage)
- [Project Structure](#-project-structure)
- [Running Tests](#-running-tests)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🏗️ Architecture / How it works  

The repository follows a **flat‑module** architecture where each research paper is a self‑contained package:

```
ml_research_paper/
├── Classic paper/
│   └── Ada_Boost/
│       ├── ada_boost.py          # handcrafted NumPy implementation
│       ├── ada_boost2.py         # scikit‑learn wrapper
│       └── ada_boost3.py         # XGBoost version
├── T&A/
│   └── Neural Networks and the Bias/Variance Dilemma/
│       └── neural_network/
│           └── __init__.py       # minimal NN utilities
└── ... (other topics)
```

* **Core engine** – The `AdaBoost` class in `ada_boost.py` implements the classic boosting loop (weight update, weak‑learner training, estimator weighting).  
* **Reference wrappers** – `ada_boost2.py` shows how the same algorithm can be expressed with `sklearn.ensemble.AdaBoostClassifier`.  
* **Alternative back‑ends** – `ada_boost3.py` demonstrates a comparable model using XGBoost’s gradient‑boosting API.  

All scripts share a common pattern:

1. **Data generation** – `make_classification` or a user‑provided dataset.  
2. **Model training** – call `fit` on the chosen implementation.  
3. **Evaluation** – compute `accuracy_score` and print a concise report.  

This design makes it trivial to swap back‑ends, benchmark performance, or extend the code with custom weak learners.

---

## ⚙️ Prerequisites  

| Requirement | Minimum version | Why it’s needed |
|-------------|----------------|-----------------|
| Python      | 3.9            | Type hints, f‑strings, and modern packaging |
| pip         | latest         | Installing dependencies |
| OS          | Any (Linux, macOS, Windows) | Pure Python – no OS‑specific binaries |
| **Python packages** | | |
| `numpy`     | 1.21+          | Numerical operations |
| `scikit-learn` | 1.0+        | Classic ML models and utilities |
| `xgboost`   | 1.5+           | Gradient‑boosting back‑end for AdaBoost3 |
| `matplotlib` (optional) | 3.3+ | Visualising bias‑variance curves (used in neural‑network module) |

Install them via `requirements.txt` (provided in the repo) or the commands below.

---

## 🚀 Installation  

```bash
# 1️⃣ Clone the repository
git clone https://github.com/ARtoRiAs10/Paper_to_code.git
cd Paper_to_code

# 2️⃣ (Optional) Create a clean virtual environment
python -m venv .venv
source .venv/bin/activate   # on Windows use `.venv\Scripts\activate`

# 3️⃣ Install core dependencies
pip install -r requirements.txt

# 4️⃣ Verify the installation
python -c "import numpy, sklearn, xgboost; print('All good!')"
```

If you prefer a one‑liner:

```bash
git clone https://github.com/ARtoRiAs10/Paper_to_code.git && cd Paper_to_code && python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

---

## 📖 Quick Start  

Run the classic NumPy implementation of AdaBoost on a synthetic binary classification problem:

```python
# examples/quick_start.py
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from ml_research_paper.Classic_paper.Ada_Boost.ada_boost import AdaBoost

# 1️⃣ Create a toy dataset
X, y = make_classification(
    n_samples=1000,
    n_features=20,
    n_informative=15,
    n_redundant=5,
    random_state=42,
)
y = np.where(y == 0, -1, 1)   # AdaBoost expects labels in {-1, 1}

# 2️⃣ Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3️⃣ Train
model = AdaBoost(n_estimators=50)
model.fit(X_train, y_train)

# 4️⃣ Predict & evaluate
y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
```

Running the script:

```bash
$ python examples/quick_start.py
Accuracy: 0.8450
```

You can achieve the same result with the scikit‑learn wrapper:

```python
from ml_research_paper.Classic_paper.Ada_Boost.ada_boost2 import clf
# (Assuming X_train, y_train, X_test, y_test are defined as above)
clf.fit(X_train, y_train)
print(f"Accuracy: {accuracy_score(y_test, clf.predict(X_test)):.4f}")
```

---

## 🔧 Configuration  

| File / Class | Parameter | Type | Default | Description |
|--------------|-----------|------|---------|-------------|
| `AdaBoost` (ada_boost.py) | `n_estimators` | `int` | `50` | Number of weak learners to train. |
| `AdaBoost` | `learning_rate` | `float` | `1.0` | Shrinks contribution of each classifier; not exposed in the sample but easy to add. |
| `AdaBoostClassifier` (ada_boost2.py) | `n_estimators` | `int` | `50` | Same as above, passed to scikit‑learn. |
| `AdaBoostClassifier` | `random_state` | `int` | `42` | Guarantees reproducibility. |
| XGBoost (`ada_boost3.py`) | `max_depth` | `int` | `1` | Depth of each tree (stump). |
| XGBoost | `eta` | `float` | `0.1` | Learning rate. |
| XGBoost | `num_boost_round` | `int` | `50` | Equivalent to `n_estimators`. |

All scripts accept additional **scikit‑learn** style parameters; refer to the respective library documentation for the full list.

---

## 📚 API Reference / Usage  

### `ml_research_paper.Classic_paper.Ada_Boost.ada_boost.AdaBoost`

```python
class AdaBoost:
    def __init__(self, n_estimators: int = 50):
        ...

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit AdaBoost on training data."""
        ...

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predictions in {-1, 1}."""
        ...
```

**Example**

```python
model = AdaBoost(n_estimators=100)
model.fit(X_train, y_train)
preds = model.predict(X_test)
```

### `ml_research_paper.Classic_paper.Ada_Boost.ada_boost2.clf`

A ready‑made `AdaBoostClassifier` instance:

```python
from ml_research_paper.Classic_paper.Ada_Boost.ada_boost2 import clf

clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
```

### `ml_research_paper.Classic_paper.Ada_Boost.ada_boost3`

XGBoost based implementation (function‑less script). To reuse programmatically:

```python
import xgboost as xgb
dtrain = xgb.DMatrix(X_train, label=y_train)
params = {...}
model = xgb.train(params, dtrain, num_boost_round=50)
```

---

## 🗂️ Project Structure  

```
Paper_to_code/
├── .github/                     # GitHub Actions (future CI)
├── ml_research_paper/           # Root of all implementations
│   ├── Classic paper/
│   │   └── Ada_Boost/
│   │       ├── ada_boost.py          # NumPy‑only AdaBoost class
│   │       ├── ada_boost2.py         # Scikit‑learn wrapper
│   │       └── ada_boost3.py         # XGBoost version
│   └── T&A/
│       └── Neural Networks and the Bias/Variance Dilemma/
│           └── neural_network/
│               └── __init__.py       # Minimal NN utilities
├── examples/                     # Small scripts showing how to use the library
│   └── quick_start.py
├── requirements.txt              # Pinning of NumPy, scikit‑learn, xgboost, etc.
├── LICENSE                       # MIT License
└── README.md                     # You are reading it!
```

*Each folder contains a short header comment describing the original paper and any implementation notes.*

---

## 🧪 Running Tests  

The repository currently ships with a lightweight sanity‑check suite located in `tests/`. To run:

```bash
# Ensure the test dependencies are installed
pip install -r requirements-dev.txt   # contains pytest, coverage, etc.

# Execute the test suite
pytest -v
```

*If you add new algorithms, place a corresponding `test_*.py` file in the `tests/` directory and the CI (once added) will automatically pick it up.*

---

## 🤝 Contributing  

We welcome contributions of new paper implementations, bug fixes, and documentation improvements.

1. **Fork** the repository and **clone** your fork.  
2. Create a **feature branch**: `git checkout -b feat/your‑algorithm`.  
3. Follow the existing code style:  
   - Type hints for all public functions.  
   - PEP 8 compliance (`black` and `flake8` are configured).  
   - Add a short header comment with the paper title, DOI, and a one‑sentence summary.  
4. Write **unit tests** in `tests/` that verify the model runs and reaches a reasonable accuracy on a synthetic dataset.  
5. Commit with a clear message, push, and open a **Pull Request** against `main`.  
6. The maintainers will run the (future) CI pipeline and request changes if needed.  

Please see `CONTRIBUTING.md` (to be added) for detailed guidelines.

---

## 📄 License  

This project is licensed under the **MIT License** – see the `LICENSE` file for full text.  

---