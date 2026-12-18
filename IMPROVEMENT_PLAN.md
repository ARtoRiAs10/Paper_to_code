# Paper-to-Code — Master Roadmap

> **Goal:** Turn this repository into the most complete, runnable, and well‑documented collection of
> **classic + pivotal‑shift AI papers** implemented from scratch across every major field:
> Deep Learning, CNN, RNN/Sequence, Transformers/LLM, Generative, GNN, RL **& Agentic AI**,
> Adversarial Robustness, Self‑Supervised, Efficient/Compression, Multimodal, Speech/Audio,
> Time Series, RL for Trading, and Theory.
>
> **Companion documents:**
> - [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md) — migration steps, sprint breakdown, template, CI/CD, PR workflow.
> - [`BENCHMARK_ROADMAP.md`](BENCHMARK_ROADMAP.md) — datasets, metrics, hardware tiers, benchmark phases, reporting, KPIs.

---

## 1. Audit of Current Repository

### What exists today (good base)
| Field | Existing implementations | Files |
|---|---|---|
| Classic ML | Perceptron, Backprop, SVM, AdaBoost, Gradient Boosting | 16 |
| Deep Learning | LeNet, AlexNet/ImageNet, Dropout, BatchNorm, Transformer | 25 |
| Ensemble | Random Forest, LDA | 13 |
| Generative | GAN (incomplete, TF script cut off) | 1 |
| NLP | Word2Vec, BERT | 16 |
| RL | Q‑Learning, DQN, PPO, REINFORCE, Playing Atari | 9 |
| Theory & Analysis | Bias/Variance, "No Free Lunch"/`A Priori` | 15 |
| Trading | Empty scaffold (base/config/examples/paper/platforms/strategies) | 0 |

### Gaps & debt
- ❌ **Missing fields entirely:** CNN architecture family, RNN/LSTM/GRU, GNN, Adversarial, SSL, Diffusion/VAE, Vision Transformers, LLM/agentic, Efficient/Compression, Multimodal, Speech/Audio, Time Series.
- ❌ **Incomplete code:** `GAN_tf.py` is truncated; `DQN.py` has a comment instead of a training loop.
- ❌ **No `requirements.txt` for DL** (only classic ML + trading SDKs, and no `torch`/`tensorflow`/`networkx`).
- ❌ **Inconsistent layout:** `Classic paper` (space), `T&A`, `Deep_Learning`, `Generative_model`, `RL`/`RLT` duplicate.
- ❌ **No tests, CI, linting, type checking, or `.gitignore`.**
- ❌ **No paper metadata / citations / README per implementation.**
- ❌ **Mixed frameworks with no convention** (NumPy, sklearn, TensorFlow/Keras, PyTorch, XGBoost).
- ❌ **No benchmarks, reproducibility scripts, or checkpoints/weights strategy.**

---

## 2. Guiding Principles

1. **Paper → runnable code, not pseudocode.** Every folder has `train.py` + `eval.py` + `test_model.py` that actually run.
2. **One canonical framework per family:**
   - Classic ML / Theory → **NumPy** + scikit‑learn reference.
   - Deep Learning / CNN / RNN / Transformers / GNN / RL / Generative / Adversarial → **PyTorch** (primary), optional JAX or HF reference.
   - Keep a NumPy "from scratch" variant where it teaches the core idea (e.g., backprop, attention).
3. **Every implementation ships with:** `paper.yaml`, `README.md`, `config.py`, `model.py`, `train.py`, `eval.py`, `test_model.py`, `requirements.txt`.
4. **Small and large configs:** a `tiny`/`smoke` config runs on CPU in <1 min; a `paper` config reproduces reported setup.
5. **Reproducibility:** fixed seeds, deterministic flags, logged hyperparameters, benchmark table.
6. **Never mutate existing user code without a migration path;** move + redirect via `__init__.py` shims.

---

## 3. Target Repository Structure

```
Paper_to_code/
├── pyproject.toml                 # package + optional dependency groups
├── requirements.txt               # core: numpy, scipy, matplotlib, sklearn, pandas
├── requirements-dev.txt           # pytest, ruff, black, mypy, pre-commit
├── requirements-torch.txt         # torch, torchvision, transformers, timm, datasets
├── requirements-gnn.txt           # torch-geometric, networkx, ogb
├── requirements-rl.txt            # gymnasium, stable-baselines3, pettingzoo
├── .pre-commit-config.yaml
├── .gitignore
├── Makefile                       # make test / lint / smoke / benchmark
├── .github/workflows/ci.yml
├── docs/
│   ├── CONTRIBUTING.md
│   ├── PAPER_TEMPLATE.md
│   ├── BENCHMARKS.md
│   └── ROADMAP.md
├── scripts/
│   ├── new_paper.py               # scaffold from template
│   ├── smoke_test_all.py          # import + 1-forward-pass over every paper
│   ├── run_benchmarks.py
│   └── verify_reproducibility.py
├── tests/                         # cross-repo integration tests
├── paper_implementations/         # RENAME of ml_research_paper
│   ├── _template/
│   ├── 01_classic_ml/
│   ├── 02_deep_learning_foundations/
│   ├── 03_cnn/
│   ├── 04_rnn_sequence/
│   ├── 05_transformers_llm/
│   ├── 06_vision_transformers/
│   ├── 07_generative_models/
│   ├── 08_self_supervised/
│   ├── 09_graph_neural_networks/
│   ├── 10_reinforcement_learning/
│   │   ├── value_based/
│   │   ├── policy_gradient/
│   │   ├── actor_critic/
│   │   ├── model_based/
│   │   ├── offline_rl/
│   │   └── agentic_llm/
│   ├── 11_adversarial_robustness/
│   ├── 12_efficient_compression/
│   ├── 13_multimodal/
│   ├── 14_speech_audio/
│   ├── 15_time_series/
│   ├── 16_rl_trading/
│   └── 17_theory_analysis/
└── README.md
```

### Standard paper folder template
```
resnet/
├── paper.yaml            # title, authors, year, venue, arXiv/DOI, keywords, status
├── README.md             # summary, key idea, run commands, results, citation
├── config.py             # dataclass configs (smoke / cifar / imagenet)
├── model.py              # clean implementation
├── train.py              # training loop + logging
├── eval.py               # accuracy/metrics
├── inference.py          # single-sample demo
├── test_model.py         # shapes, gradient check, overfit-one-batch
├── benchmark.py          # params, FLOPs, throughput
└── requirements.txt      # optional extras
```

`paper.yaml` schema:
```yaml
paper:
  title: "Deep Residual Learning for Image Recognition"
  authors: ["Kaiming He", "Xiangyu Zhang", "Shaoqing Ren", "Jian Sun"]
  year: 2015
  venue: "CVPR 2016"
  arxiv: "1512.03385"
  pivotal_shift: "Enabled 100+ layer networks via residual connections"
  keywords: [cnn, residual, imagenet]
implementation:
  framework: pytorch
  status: complete        # complete | partial | stub | planned
  verified: true
  smoke_minutes: 1
  paper_reproduction: true
```

---

## 4. Coverage Matrix — Every Pivotal Paper

Legend: ✅ exists · 🟡 exists but incomplete · 🔴 missing · Priority: **P0** must‑have, **P1** should‑have, **P2** nice‑to‑have.

### 4.1 Classic ML & Statistical Learning (`01_classic_ml`)
| Paper | Year | Pivotal shift | Status | Priority |
|---|---|---|---|---|
| Perceptron — Rosenblatt | 1958 | First trainable neuron | ✅ | P0 |
| Backpropagation — Rumelhart/Hinton/Williams | 1986 | Made multilayer nets trainable | ✅ | P0 |
| SVM — Cortes & Vapnik | 1995 | Kernel margin classifiers | ✅ | P0 |
| AdaBoost — Freund & Schapire | 1997 | Boosting theory | ✅ | P0 |
| Random Forest — Breiman | 2001 | Bagged trees | ✅ | P0 |
| Gradient Boosting — Friedman | 2001 | Functional gradient descent | ✅ | P0 |
| LDA — Blei et al. | 2003 | Topic modeling | ✅ | P2 |
| **XGBoost** — Chen & Guestrin | 2016 | Scalable GBDT dominance | 🔴 | P0 |
| **LightGBM** — Ke et al. | 2017 | Leaf‑wise histogram GBDT | 🔴 | P1 |
| **CatBoost** — Prokhorenkova et al. | 2018 | Ordered boosting | 🔴 | P2 |
| **t‑SNE** — van der Maaten & Hinton | 2008 | Visualization | 🔴 | P2 |
| **UMAP** — McInnes et al. | 2018 | Manifold learning | 🔴 | P2 |
| **k‑means / EM / PCA** foundations | — | Core unsupervised | 🔴 | P1 |

### 4.2 Deep Learning Foundations (`02_deep_learning_foundations`)
| Paper | Year | Pivotal shift | Status | Priority |
|---|---|---|---|---|
| **LSTM** — Hochreiter & Schmidhuber | 1997 | Long‑range memory | 🔴 | P0 |
| **GRU** — Cho et al. | 2014 | Efficient gating | 🔴 | P0 |
| **Dropout** — Srivastava et al. | 2014 | Regularization that enabled deep nets | ✅ | P0 |
| **Batch Normalization** — Ioffe & Szegedy | 2015 | Stable deep training | ✅ | P0 |
| **Layer/RMS Norm** | 2016/2019 | Transformer normalization | 🔴 | P1 |
| **Xavier/Glorot & He init** | 2010/2015 | Trainability of deep nets | 🔴 | P1 |
| **Adam / AdamW** — Kingma & Ba; Loshchilov | 2014/2017 | Default optimizer | 🔴 | P0 |
| **Weight Decay / SGD momentum** | — | Optimization basics | 🟡 | P1 |

### 4.3 CNN Architectures (`03_cnn`)
| Architecture | Paper | Year | Pivotal shift | Status | Priority |
|---|---|---|---|---|---|
| LeNet‑5 | LeCun et al. | 1998 | First practical CNN | ✅ | P0 |
| AlexNet | Krizhevsky et al. | 2012 | ImageNet breakthrough → deep learning era | ✅ | P0 |
| **VGG** | Simonyan & Zisserman | 2014 | Depth with 3×3 convs | 🔴 | P0 |
| **GoogLeNet/Inception** | Szegedy et al. | 2014 | Multi‑scale inception | 🔴 | P0 |
| **ResNet** | He et al. | 2015 | Residual connections (>100 layers) | 🔴 | P0 |
| **DenseNet** | Huang et al. | 2017 | Dense connectivity | 🔴 | P1 |
| **SENet** | Hu et al. | 2018 | Channel attention | 🔴 | P1 |
| **MobileNetV2/V3** | Sandler/Howard | 2018/2019 | Mobile efficiency | 🔴 | P1 |
| **EfficientNet** | Tan & Le | 2019 | Compound scaling | 🔴 | P0 |
| **RegNet** | Radosavovic et al. | 2020 | Design space | 🔴 | P2 |
| **RepVGG** | Ding et al. | 2021 | Re‑parameterization | 🔴 | P2 |
| **ConvNeXt** | Liu et al. | 2022 | Modern pure ConvNet | 🔴 | P1 |
| **U‑Net** | Ronneberger et al. | 2015 | Segmentation backbone | 🔴 | P0 |
| **Mask R‑CNN / Faster R‑CNN** | He/Ren | 2017/2015 | Detection | 🔴 | P1 |
| **YOLO** | Redmon et al. | 2016 | Real‑time detection | 🔴 | P1 |
| **ViT** | Dosovitskiy et al. | 2021 | Transformer for vision (see 06) | 🔴 | P0 |

### 4.4 RNN / Sequence Models (`04_rnn_sequence`)
| Paper | Year | Pivotal shift | Status | Priority |
|---|---|---|---|---|
| **Seq2Seq** — Sutskever et al. | 2014 | Encoder–decoder translation | 🔴 | P0 |
| **Bahdanau Attention** | 2015 | Attention before Transformers | 🔴 | P0 |
| **Transformer‑XL** — Dai et al. | 2019 | Segment recurrence, long context | 🔴 | P1 |
| **Reformer** — Kitaev et al. | 2020 | Efficient attention | 🔴 | P2 |
| **Linear Transformer / Performer** | 2020/2021 | O(n) attention | 🔴 | P1 |
| **Mamba / SSM** — Gu & Dao | 2023 | Linear‑time state space models | 🔴 | P0 |
| **RWKV** — Peng et al. | 2023 | RNN with Transformer quality | 🔴 | P1 |
| **RetNet** — Sun et al. | 2023 | Retention alternative | 🔴 | P2 |
| **xLSTM** — Beck et al. | 2024 | Modernized LSTM | 🔴 | P1 |
| **Mamba‑2** — Dao & Gu | 2024 | Structured SSM speed/quality | 🔴 | P2 |

### 4.5 Transformers & LLMs (`05_transformers_llm`)
| Paper | Year | Pivotal shift | Status | Priority |
|---|---|---|---|---|
| **Attention Is All You Need** — Vaswani et al. | 2017 | Transformer architecture | 🟡 | P0 |
| **BERT** — Devlin et al. | 2019 | Pretrained bidirectional LLM | 🟡 | P0 |
| **GPT‑1/2/3** — Radford et al. | 2018–2020 | Autoregressive scaling → few‑shot | 🔴 | P0 |
| **RoBERTa** — Liu et al. | 2019 | Better BERT pretraining | 🔴 | P1 |
| **T5** — Raffel et al. | 2020 | Text‑to‑text unification | 🔴 | P1 |
| **DeBERTa** — He et al. | 2021 | Disentangled attention | 🔴 | P2 |
| **LLaMA** — Touvron et al. | 2023 | Open foundation LLM | 🔴 | P0 |
| **Mistral** — Jiang et al. | 2023 | Sliding window + GQA | 🔴 | P1 |
| **GPTQ / AWQ** | 2022/2023 | LLM quantization | 🔴 | P1 |
| **LoRA / QLoRA** — Hu et al.; Dettmers et al. | 2021/2023 | Parameter‑efficient fine‑tuning | 🔴 | P0 |
| **InstructGPT / RLHF** — Ouyang et al. | 2022 | Alignment via human feedback | 🔴 | P0 |
| **DPO** — Rafailov et al. | 2023 | RL‑free alignment | 🔴 | P0 |
| **Chain‑of‑Thought** — Wei et al. | 2022 | Reasoning in LLMs | 🔴 | P1 |
| **RAG** — Lewis et al. | 2020 | Retrieval‑augmented generation | 🔴 | P1 |

### 4.6 Vision Transformers (`06_vision_transformers`)
| Model | Paper | Year | Pivotal shift | Status | Priority |
|---|---|---|---|---|---|
| **ViT** — Dosovitskiy et al. | 2021 | Pure transformer for images | 🔴 | P0 |
| **DeiT** — Touvron et al. | 2021 | Data‑efficient ViT training | 🔴 | P1 |
| **Swin** — Liu et al. | 2021 | Hierarchical shifted windows | 🔴 | P0 |
| **BEiT** — Bao et al. | 2022 | Masked image modeling | 🔴 | P1 |
| **MAE** — He et al. | 2022 | Masked autoencoders | 🔴 | P0 |
| **DINOv2** — Oquab et al. | 2024 | Vision foundation features | 🔴 | P1 |
| **ConvNeXt V2** | Woo et al. | 2023 | Fully conv masked pretraining | 🔴 | P2 |
| **EVA** | Fang et al. | 2023 | MIM at scale | 🔴 | P2 |

### 4.7 Generative Models (`07_generative_models`)
| Category | Paper | Year | Pivotal shift | Status | Priority |
|---|---|---|---|---|---|
| GAN | Goodfellow et al. | 2014 | Adversarial generation | 🟡 | P0 |
| DCGAN | Radford et al. | 2016 | Stable GAN training | 🔴 | P0 |
| WGAN / WGAN‑GP | Arjovsky et al. | 2017 | Wasserstein objective | 🔴 | P1 |
| StyleGAN / StyleGAN2/3 | Karras et al. | 2018–2021 | Photorealistic generation | 🔴 | P1 |
| VAE | Kingma & Welling | 2014 | Variational autoencoding | 🔴 | P0 |
| β‑VAE / VQ‑VAE | Higgins; van den Oord | 2017 | Disentangled/vector quantized | 🔴 | P1 |
| PixelCNN | van den Oord et al. | 2016 | Autoregressive images | 🔴 | P2 |
| DDPM | Ho et al. | 2020 | Diffusion models | 🔴 | P0 |
| DDIM / Score SDE | Song et al. | 2020/2021 | Fast/sampled diffusion | 🔴 | P1 |
| Latent Diffusion / Stable Diffusion | Rombach et al. | 2022 | Text‑to‑image at scale | 🔴 | P0 |
| DiT | Peebles & Xie | 2023 | Diffusion transformer | 🔴 | P1 |
| Flow Matching / Rectified Flow | Lipman; Liu | 2022/2023 | Modern generative paradigm | 🔴 | P2 |
| Normalizing Flows (NICE/RealNVP/Glow) | Dinh; Kingma | 2015–2018 | Exact likelihood | 🔴 | P2 |
| Consistency Models | Song et al. | 2023 | One‑step generation | 🔴 | P2 |

### 4.8 Self‑Supervised Learning (`08_self_supervised`)
| Paradigm | Paper | Year | Pivotal shift | Status | Priority |
|---|---|---|---|---|---|
| Word2Vec | Mikolov et al. | 2013 | Learned embeddings | ✅ | P0 |
| **SimCLR** — Chen et al. | 2020 | Contrastive pretraining | 🔴 | P0 |
| **MoCo v1/v2/v3** — He et al. | 2020 | Momentum contrast | 🔴 | P1 |
| **BYOL** — Grill et al. | 2020 | No negative pairs | 🔴 | P1 |
| **SimSiam** — Chen & He | 2021 | Stop‑gradient simplicity | 🔴 | P2 |
| **DINO** — Caron et al. | 2021 | Self‑distillation | 🔴 | P1 |
| **CLIP** — Radford et al. | 2021 | Vision–language contrastive | 🔴 | P0 |
| **Masked LM / ELECTRA** | 2019/2020 | Bidirectional/RTD pretraining | 🔴 | P2 |
| **VICReg / Barlow Twins** | 2021/2022 | Non‑contrastive SSL | 🔴 | P2 |

### 4.9 Graph Neural Networks & Graph Learning (`09_graph_neural_networks`)

**A. Embedding & early graph methods**
| Paper | Year | Pivotal shift | Status | Priority |
|---|---|---|---|---|
| DeepWalk | Perozzi et al. | 2014 | Random‑walk node embeddings | 🔴 | P1 |
| LINE | Tang et al. | 2015 | Large‑scale edge embeddings | 🔴 | P2 |
| node2vec | Grover & Leskovec | 2016 | Biased random walks | 🔴 | P1 |
| TransE | Bordes et al. | 2013 | Knowledge graph embeddings | 🔴 | P1 |
| ComplEx / RotatE | Trouillon; Sun | 2016/2019 | Complex/relational KG embeddings | 🔴 | P2 |
| DGI | Veličković et al. | 2019 | Self‑supervised graph pretraining | 🔴 | P1 |

**B. Spectral & message‑passing GNNs**
| Paper | Year | Pivotal shift | Status | Priority |
|---|---|---|---|---|
| ChebNet | Defferrard et al. | 2016 | Spectral graph filters | 🔴 | P2 |
| GCN | Kipf & Welling | 2017 | Graph convolutions (seminal) | 🔴 | P0 |
| MPNN | Gilmer et al. | 2017 | Unified message passing | 🔴 | P1 |
| GraphSAGE | Hamilton et al. | 2017 | Inductive sampling | 🔴 | P0 |
| GAT | Veličković et al. | 2018 | Attention on graphs | 🔴 | P0 |
| GIN | Xu et al. | 2019 | Expressiveness (1‑WL) | 🔴 | P1 |
| PNA | Corso et al. | 2020 | Principal neighborhood aggregation | 🔴 | P2 |
| GatedGCN | Bresson & Laurent | 2017 | Edge‑gated residual GNN | 🔴 | P2 |

**C. Scalable, sampling & pooling**
| Paper | Year | Pivotal shift | Status | Priority |
|---|---|---|---|---|
| GraphSAINT | Zeng et al. | 2020 | Subgraph sampling | 🔴 | P1 |
| Cluster‑GCN | Chiang et al. | 2019 | Graph clustering for scale | 🔴 | P2 |
| SIGN | Rossi et al. | 2020 | Precomputed multi‑hop diffusion | 🔴 | P2 |
| LADIES | Zou et al. | 2019 | Layer‑dependent sampling | 🔴 | P2 |
| DiffPool | Ying et al. | 2018 | Differentiable graph pooling | 🔴 | P1 |
| MinCutPool / SAGPool | Bianchi; Lee | 2020/2019 | Spectral/top‑k pooling | 🔴 | P2 |

**D. Graph Transformers & positional encoding**
| Paper | Year | Pivotal shift | Status | Priority |
|---|---|---|---|---|
| Graph Transformer | Dwivedi & Bresson | 2021 | Transformer on graphs | 🔴 | P1 |
| Graphormer | Ying et al. | 2021 | Structural encodings, SOTA molecules | 🔴 | P1 |
| GraphGPS | Rampášek et al. | 2022 | Hybrid MPNN + Transformer | 🔴 | P2 |
| Exphormer | Shirzad et al. | 2023 | Sparse scalable graph transformers | 🔴 | P2 |
| SignNet / BasisNet | Lim et al. | 2022 | Sign‑invariant spectral encodings | 🔴 | P2 |

**E. Heterogeneous & knowledge graphs**
| Paper | Year | Pivotal shift | Status | Priority |
|---|---|---|---|---|
| R‑GCN | Schlichtkrull et al. | 2018 | Relational GCN | 🔴 | P1 |
| HAN | Wang et al. | 2019 | Heterogeneous attention | 🔴 | P2 |
| HGT | Hu et al. | 2020 | Heterogeneous Graph Transformer | 🔴 | P1 |
| CompGCN | Vashishth et al. | 2020 | Compositional multi‑relational GNN | 🔴 | P2 |
| Graph RAG | Edge et al. | 2024 | Graph‑structured retrieval for LLMs | 🔴 | P1 |

**F. Generative, self‑supervised & temporal graph models**
| Paper | Year | Pivotal shift | Status | Priority |
|---|---|---|---|---|
| GraphVAE | Simonovsky & Komodakis | 2018 | Graph generation | 🔴 | P2 |
| GraphRNN | You et al. | 2018 | Autoregressive graph generation | 🔴 | P2 |
| JT‑VAE | Jin et al. | 2018 | Junction‑tree molecule generation | 🔴 | P2 |
| DiGress | Vignac et al. | 2023 | Discrete diffusion for graphs | 🔴 | P1 |
| GraphCL / GRACE | You; Zhu | 2020 | Graph contrastive learning | 🔴 | P1 |
| InfoGraph | Sun et al. | 2020 | Mutual‑information graph SSL | 🔴 | P2 |
| TGN | Rossi et al. | 2020 | Temporal graph networks | 🔴 | P1 |
| EvolveGCN / TGAT | Pareja; Xu | 2020 | Dynamic/temporal GNNs | 🔴 | P2 |

**G. Geometric / equivariant GNNs (molecules & physics)**
| Paper | Year | Pivotal shift | Status | Priority |
|---|---|---|---|---|
| SchNet | Schütt et al. | 2017 | Continuous‑filter molecular GNN | 🔴 | P1 |
| DimeNet | Gasteiger et al. | 2020 | Directional message passing | 🔴 | P2 |
| EGNN | Satorras et al. | 2021 | E(n)‑equivariant GNN | 🔴 | P1 |
| PaiNN | Schütt et al. | 2021 | Equivariant message passing | 🔴 | P2 |
| NequIP | Batzner et al. | 2022 | E(3)‑equivariant interatomic potentials | 🔴 | P2 |

**H. Datasets / benchmarks used**
- Planetoid: Cora, CiteSeer, PubMed (node classification).
- OGB: `ogbn-arxiv`, `ogbn-products`, `ogbg-molhiv`, `ogbl-ppa`, `ogbl-collab`.
- Molecules: ZINC, QM9, MolHIV, OGB‑LSC.
- TU datasets: MUTAG, PROTEINS, NCI1, IMDB‑B.
- Heterogeneous: ACM, DBLP, IMDB, OAG.
- Temporal: Wikipedia, Reddit, JODIE, MOOC.

**I. Graph implementation prerequisites**
- `requirements-gnn.txt`: `torch-geometric`, `networkx`, `ogb`, `dgl` (optional).
- Shared `graph_utils.py`: data loaders, neighbor sampling, WL‑test checker, graph batching.
- Every GNN folder must include: `model.py`, `data.py`, `train.py`, `test_model.py` with Cora smoke task.

### 4.10 Reinforcement Learning & Agentic AI (`10_reinforcement_learning`)
| Category | Paper | Year | Pivotal shift | Status | Priority |
|---|---|---|---|---|---|
| Q‑Learning | Watkins & Dayan | 1992 | Value iteration learning | ✅ | P0 |
| REINFORCE | Williams | 1992 | Policy gradient | ✅ | P0 |
| **DQN** — Mnih et al. | 2015 | Deep RL from pixels (Atari) | 🟡 | P0 |
| **Double DQN** — van Hasselt et al. | 2016 | Fix overestimation | 🔴 | P0 |
| **Dueling DQN** — Wang et al. | 2016 | Advantage decomposition | 🔴 | P0 |
| **Prioritized Experience Replay** | Schaul et al. | 2016 | Sample efficiency | 🔴 | P1 |
| **Rainbow** — Hessel et al. | 2018 | Combined DQN → superhuman Atari | 🔴 | P0 |
| **A3C** — Mnih et al. | 2016 | Asynchronous actor‑critic | 🔴 | P1 |
| **PPO** — Schulman et al. | 2017 | Stable default policy optimizer | 🟡 | P0 |
| **DDPG** — Lillicrap et al. | 2016 | Continuous control | 🔴 | P1 |
| **TD3** — Fujimoto et al. | 2018 | Twin critics | 🔴 | P1 |
| **SAC** — Haarnoja et al. | 2018 | Maximum entropy RL | 🔴 | P0 |
| **AlphaGo / AlphaZero** — Silver et al. | 2016–2018 | Self‑play superhuman | 🔴 | P0 |
| **MuZero** — Schrittwieser et al. | 2020 | Learned model + planning | 🔴 | P1 |
| **World Models / Dreamer** | Ha & Schmidhuber; Hafner | 2018–2023 | Model‑based imagination | 🔴 | P1 |
| **Decision Transformer** | Chen et al. | 2021 | RL as sequence modeling | 🔴 | P1 |
| **Offline RL: CQL / IQL** | Kumar; Kostrikov | 2020/2022 | Offline learning | 🔴 | P2 |
| **ReAct** — Yao et al. | 2022 | Reasoning + acting with tools | 🔴 | P0 |
| **Reflexion** — Shinn et al. | 2023 | Verbal self‑reflection | 🔴 | P1 |
| **Toolformer** — Schick et al. | 2023 | Self‑taught tool use | 🔴 | P1 |
| **AutoGPT / multi‑agent** | 2023 | Autonomous agent loops | 🔴 | P2 |
| **LATS / Tree‑of‑Thought agents** | 2023 | Search + LLM agents | 🔴 | P2 |

### 4.11 Adversarial Robustness (`11_adversarial_robustness`)
| Category | Paper | Year | Pivotal shift | Status | Priority |
|---|---|---|---|---|---|
| **FGSM** — Goodfellow et al. | 2015 | Existence of adversarial examples | 🔴 | P0 |
| **PGD** — Madry et al. | 2018 | Strong attack + robust training | 🔴 | P0 |
| **C&W Attack** — Carlini & Wagner | 2017 | Reliable minimum‑distance attack | 🔴 | P1 |
| **DeepFool** — Moosavi‑Dezfooli et al. | 2016 | Minimal perturbations | 🔴 | P2 |
| **AutoAttack** — Croce & Hein | 2020 | Standardized robust evaluation | 🔴 | P1 |
| **TRADES** — Zhang et al. | 2019 | Trade‑off loss | 🔴 | P0 |
| **MART / AWP** | 2020 | Improved robust training | 🔴 | P2 |
| **Randomized Smoothing** — Cohen et al. | 2019 | Certified robustness | 🔴 | P1 |
| **Adversarial Training (Madry)** | 2018 | Robust optimization baseline | 🔴 | P0 |

### 4.12 Efficient AI / Compression (`12_efficient_compression`)
| Technique | Paper | Year | Pivotal shift | Status | Priority |
|---|---|---|---|---|---|
| **Knowledge Distillation** — Hinton et al. | 2015 | Compress large → small | 🔴 | P0 |
| **Pruning / Lottery Ticket** — Frankle & Carbin | 2019 | Sparse subnetworks | 🔴 | P1 |
| **Quantization‑Aware Training** | Jacob et al. | 2018 | Edge deployment | 🔴 | P2 |
| **LoRA / QLoRA** | Hu; Dettmers | 2021/2023 | Efficient LLM fine‑tuning | 🔴 | P0 |
| **BitNet / 1.58‑bit LLM** | Ma et al. | 2024 | Ultra‑low precision | 🔴 | P2 |
| **Speculative Decoding** | Leviathan et al. | 2023 | Fast LLM inference | 🔴 | P1 |

### 4.13 Multimodal (`13_multimodal`)
| Paper | Year | Pivotal shift | Status | Priority |
|---|---|---|---|---|
| **CLIP** | 2021 | Joint image–text representation | 🔴 | P0 |
| **ALIGN** | 2021 | Scaling noisy image–text | 🔴 | P2 |
| **Flamingo** | 2022 | Few‑shot vision‑language | 🔴 | P2 |
| **BLIP‑2** | 2023 | Bootstrapped vision‑language | 🔴 | P1 |
| **LLaVA** | 2023 | Visual instruction tuning | 🔴 | P0 |
| **SAM** — Kirillov et al. | 2023 | Promptable segmentation | 🔴 | P1 |
| **ImageBind** | 2023 | Six‑modality binding | 🔴 | P2 |
| **Whisper** — Radford et al. | 2022 | Robust speech recognition | 🔴 | P1 |

### 4.14 Speech/Audio, Time Series, Trading, Theory
- **Speech/Audio (`14_speech_audio`):** Whisper (2022), wav2vec 2.0 (2020), HuBERT (2021), AudioMAE (2022), WaveNet (2016), Tacotron (2017).
- **Time Series (`15_time_series`):** ARIMA/ETS baselines, LSTM/GRU forecasters, N‑BEATS (2020), Informer (2021), PatchTST (2023), TimesNet (2023), Temporal Fusion Transformer (2019).
- **RL Trading (`16_rl_trading`):** keep existing scaffold; add FinRL‑style environments, replay, PPO/SAC trading agents, backtesting harness.
- **Theory & Analysis (`17_theory_analysis`):** keep Bias/Variance + No Free Lunch; add Double Descent (Belkin et al. 2019), Scaling Laws (Kaplan 2020; Hoffmann 2022), Grokking (Power 2022), Lottery Ticket theory.

---

## 5. Phased Execution Roadmap

### Phase 0 — Cleanup & Baseline (Week 1)
- [ ] Add `.gitignore`, `pyproject.toml`, `requirements.txt` (core), `requirements-dev.txt`, `Makefile`.
- [ ] Add `pre-commit` (black, ruff, mypy) and GitHub Actions CI.
- [ ] Create `_template/` + `scripts/new_paper.py` scaffolder.
- [ ] Fix truncated `GAN_tf.py`; complete `DQN.py` training loop; fix `transformer.py` import (`masks` vs `mask`).
- [ ] Add `paper.yaml` + `README.md` to all existing implementations.
- [ ] Consolidate `RLT` into `10_reinforcement_learning`; `T&A` → `17_theory_analysis`; `Classic paper` → `01_classic_ml`.

### Phase 1 — Foundations & CNN (Weeks 2–5)
- [ ] DL foundations: LSTM, GRU, Adam, init schemes, normalization variants.
- [ ] CNN: VGG, ResNet, Inception, DenseNet, MobileNet, EfficientNet, U‑Net, ConvNeXt.
- [ ] Smoke tests + `docs/BENCHMARKS.md` entries (params/FLOPs, CIFAR‑10 accuracy).

### Phase 2 — Sequence, Transformers, LLM (Weeks 6–9)
- [ ] Seq2Seq + Bahdanau attention; complete Transformer; add Transformer‑XL, Performer, Mamba, RWKV.
- [ ] GPT (small), BERT completion, RoBERTa/T5 configs, LLaMA block, LoRA, RLHF/DPO, RAG, CoT.
- [ ] Prompting/agentic: ReAct, Reflexion, Toolformer, multi‑agent runner.

### Phase 3 — Generative, SSL, Vision Transformers (Weeks 10–13)
- [ ] VAE → VQ‑VAE → DDPM → DDIM → Latent Diffusion → DiT.
- [ ] GAN family: DCGAN, WGAN‑GP, StyleGAN min.
- [ ] SSL: SimCLR, MoCo, BYOL, DINO, CLIP, MAE.
- [ ] ViT, DeiT, Swin, DINOv2, ConvNeXt V2.

### Phase 4 — GNN, RL, Adversarial (Weeks 14–18)
- [ ] GNN: GCN, GraphSAGE, GAT, GIN, Graphormer; OGB/Cora smoke tasks.
- [ ] RL: DQN suite (Double, Dueling, PER, Rainbow), PPO complete, SAC, TD3, AlphaZero, MuZero, Dreamer, Decision Transformer, offline RL.
- [ ] Adversarial: FGSM, PGD, C&W, AutoAttack, TRADES, randomized smoothing.
- [ ] Agentic RL: ReAct loop + tool env + evaluation harness.

### Phase 5 — Efficient, Multimodal, Speech, Time Series (Weeks 19–22)
- [ ] Distillation, pruning, quantization, LoRA/QLoRA, speculative decoding.
- [ ] CLIP, BLIP‑2, LLaVA, SAM, Whisper, ImageBind.
- [ ] Time‑series models + trading RL environments.
- [ ] Theory: Double descent, scaling laws, grokking.

### Phase 6 — Quality, Docs, Community (Weeks 23–24)
- [ ] ≥90% test coverage; every paper has smoke test and benchmark.
- [ ] Reproducibility verification against reported metrics.
- [ ] Docs site / dashboard (Streamlit) + tutorials.
- [ ] Contribution templates, issue/PR templates, release v1.0.

---

## 6. Engineering Standards

### Testing per paper
1. **Shape test:** forward pass with tiny config on random input.
2. **Gradient check:** autograd vs finite differences on small layer (from-scratch implementations).
3. **Overfit‑one‑batch:** loss → ~0 in <100 steps.
4. **Determinism:** same seed → same output.
5. **Smoke train:** 1 epoch on toy data completes, logs metric.

### CI pipeline
- `ruff` + `black --check` + `mypy` on `paper_implementations/`.
- `pytest tests/unit` on every PR (CPU, lightweight).
- Nightly `scripts/smoke_test_all.py` across all papers.
- Optional GPU workflow for benchmark configs.

### Dependency groups
```
[project.optional-dependencies]
classic = ["numpy", "scipy", "scikit-learn", "xgboost"]
torch = ["torch", "torchvision", "einops", "timm"]
llm = ["transformers", "accelerate", "peft", "datasets"]
gnn = ["torch-geometric", "networkx", "ogb"]
rl = ["gymnasium", "stable-baselines3", "pettingzoo"]
dev = ["pytest", "pytest-cov", "ruff", "black", "mypy", "pre-commit"]
```

### Benchmarking
- Track: parameters, FLOPs, peak memory, step time, accuracy.
- Datasets: CIFAR‑10/100, ImageNet‑1k subset, WikiText‑2, Cora/OGB, CartPole/MuJoCo/Atari, MNIST/Fashion‑MNIST.
- Report in `docs/BENCHMARKS.md` with hardware + seed + commit hash.

---

## 7. Success Metrics

| Metric | 3 months | 6 months | 12 months |
|---|---|---|---|
| Implemented papers | 50 | 120 | 200+ |
| Fields covered | 8 | 14 | 17 (all) |
| Smoke test pass rate | 90% | 98% | 100% |
| Paper reproduction verified | 20 | 60 | 120 |
| Test coverage | 60% | 80% | 90%+ |
| Contributors | 5 | 20 | 50+ |
| GitHub stars | 500 | 2k | 5k+ |

---

## 8. Immediate Next Actions

1. Run Phase 0 cleanup now (deps, CI, template, `.gitignore`).
2. Fix the 3 broken/incomplete existing files (GAN, DQN, Transformer import).
3. Scaffold `paper_implementations/` target tree and migrate existing folders.
4. Start Phase 1 with **ResNet + LSTM + VGG** (highest impact per effort).
5. Open GitHub milestone issues per phase.

---

*Living document — update as implementations land.*
