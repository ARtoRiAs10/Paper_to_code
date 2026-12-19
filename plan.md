# Paper Implementation Plan: 2023-2026 Prominent AI/ML Papers

**Goal:** Implement 50+ prominent papers from 2023-2026 following the repo structure with `paper.yaml`, implementation, tests, and examples.

---

## 📋 Phase 1: Foundation LLMs (5 papers) - START HERE

| # | Paper | Year | Category | arXiv | Priority |
|---|-------|------|----------|-------|----------|
| 1 | **LLaMA: Open and Efficient Foundation Language Models** | 2023 | LLM | 2302.13971 | 🔥 Critical |
| 2 | **LLaMA 2: Open Foundation and Fine-Tuned Chat Models** | 2023 | LLM | 2307.09288 | 🔥 Critical |
| 3 | **Mistral 7B** | 2023 | LLM | 2310.06825 | 🔥 Critical |
| 4 | **Mixtral of Experts** | 2024 | LLM | 2401.04088 | 🔥 Critical |
| 5 | **Mamba: Linear-Time Sequence Modeling with Selective State Spaces** | 2023 | Architecture | 2312.00752 | 🔥 Critical |

---

## 📋 Phase 2: LLM Training & Efficiency (8 papers)

| # | Paper | Year | Category | arXiv |
|---|-------|------|----------|-------|
| 6 | **QLoRA: Efficient Finetuning of Quantized LLMs** | 2023 | Finetuning | 2305.14314 |
| 7 | **FlashAttention-2: Faster Attention with Better Parallelism** | 2023 | Systems | 2307.08691 |
| 8 | **Ring Attention with Blockwise Transformers** | 2023 | Long Context | 2310.01889 |
| 9 | **Mixture-of-Depths: Dynamically Allocating Compute** | 2024 | Efficiency | 2404.02258 |
| 10 | **BitNet: Scaling 1-bit Transformers** | 2024 | Quantization | 2402.17764 |
| 11 | **BitNet b1.58: 1.58-bit LLMs** | 2024 | Quantization | 2402.17764v2 |
| 12 | **LoRA: Low-Rank Adaptation** (2021 but essential) | 2021 | Finetuning | 2106.09685 |
| 13 | **DoRA: Weight-Decomposed Low-Rank Adaptation** | 2024 | Finetuning | 2402.09353 |

---

## 📋 Phase 3: Open LLMs 2024 (8 papers)

| # | Paper | Year | Category | arXiv |
|---|-------|------|----------|-------|
| 14 | **OLMo: Accelerating the Science of Language Models** | 2024 | LLM | 2402.00838 |
| 15 | **Phi-3: Small Language Models with Big Capabilities** | 2024 | Small LLM | 2404.14219 |
| 16 | **Phi-3.5: Miniature Models** | 2024 | Small LLM | 2408.06819 |
| 17 | **Nemotron 3 Ultra** (NVIDIA) | 2024 | LLM | 2404.18933 |
| 18 | **Qwen2: Mixture-of-Experts and Dense Models** | 2024 | LLM | 2407.10671 |
| 19 | **Qwen2.5: Scaling to 72B** | 2024 | LLM | 2412.15115 |
| 20 | **Granite: IBM's Enterprise LLMs** | 2024 | LLM | 2405.02078 |
| 21 | **Gemma: Open Models from Google** | 2024 | LLM | 2403.08295 |

---

## 📋 Phase 4: Vision Foundation Models (6 papers)

| # | Paper | Year | Category | arXiv |
|---|-------|------|----------|-------|
| 22 | **Segment Anything (SAM)** | 2023 | Vision | 2304.02643 |
| 23 | **DINOv2: Learning Visual Features with Self-Supervision** | 2023 | Vision | 2304.07193 |
| 24 | **Vision Transformer (ViT) - already have** | 2021 | Vision | 2010.11929 |
| 25 | **SigLIP: Sigmoid Loss for Language-Image Pre-training** | 2023 | Vision | 2303.15343 |
| 26 | **CLIP-ViT variants / OpenCLIP** | 2023 | Vision | 2311.00001 |
| 27 | **Depth Anything: Unleashing Large-Scale Unlabeled Data** | 2024 | Vision | 2401.10891 |

---

## 📋 Phase 5: Generative Models (8 papers)

| # | Paper | Year | Category | arXiv |
|---|-------|------|----------|-------|
| 28 | **Stable Diffusion XL** | 2023 | Generative | 2307.01952 |
| 29 | **Stable Diffusion 3: Diffusion Transformers** | 2024 | Generative | 2403.03206 |
| 30 | **Scaling Laws for Diffusion Transformers (DiT)** | 2024 | Generative | 2410.08184 |
| 31 | **Flow Matching for Generative Modeling** | 2023 | Generative | 2312.01065 |
| 32 | **Rectified Flow / ReFlow** | 2023 | Generative | 2302.06100 |
| 33 | **Consistency Models** | 2023 | Generative | 2303.01469 |
| 34 | **LCM: Latent Consistency Models** | 2023 | Generative | 2310.04378 |
| 35 | **Video Generation: SORA / VideoDiT / Gen-2** | 2024 | Video | 2402.17777 |

---

## 📋 Phase 6: Multimodal & VLMs (6 papers)

| # | Paper | Year | Category | arXiv |
|---|-------|------|----------|-------|
| 36 | **LLaVA: Visual Instruction Tuning** | 2023 | VLM | 2304.08485 |
| 37 | **LLaVA-NeXT / LLaVA-1.5** | 2024 | VLM | 2401.16656 |
| 38 | **Qwen-VL / Qwen2-VL** | 2024 | VLM | 2409.12191 |
| 39 | **InternVL / InternVL-2** | 2024 | VLM | 2401.16516 |
| 40 | **IDEFICS-2 / IDEFICS3** | 2024 | VLM | 2404.03283 |
| 41 | **NVILA: Efficient Frontier VLMs** | 2024 | VLM | 2412.04468 |

---

## 📋 Phase 7: Reasoning & Alignment (5 papers)

| # | Paper | Year | Category | arXiv |
|---|-------|------|----------|-------|
| 42 | **Chain-of-Thought Prompting** (2022 but essential) | 2022 | Reasoning | 2201.11903 |
| 43 | **Self-Consistency / Tree of Thoughts** | 2023 | Reasoning | 2305.10601 |
| 44 | **KTO: Kahneman-Tversky Optimization** | 2024 | Alignment | 2402.01306 |
| 45 | **DPO: Direct Preference Optimization** | 2023 | Alignment | 2305.18290 |
| 46 | **RLHF / Constitutional AI** | 2022-2023 | Alignment | 2212.08073 |

---

## 📋 Phase 8: Specialized Domains (7 papers)

| # | Paper | Year | Category | arXiv |
|---|-------|------|----------|-------|
| 47 | **FinGPT: Open-Source Financial LLMs** | 2023 | Finance | 2306.06031 |
| 48 | **Instruct-FinGPT** | 2023 | Finance | 2306.12659 |
| 49 | **AlphaFold 3** (or ESMFold) | 2024 | Biology | 2405.06683 |
| 50 | **Graph Neural Networks: GraphGPT / LLM-GNN** | 2023 | Graph | 2310.02152 |
| 51 | **Code LLMs: CodeLlama / StarCoder2 / DeepSeek-Coder** | 2024 | Code | 2402.19173 |
| 52 | **Audio: AudioLM / MusicLM / AudioGen** | 2023 | Audio | 2301.12578 |
| 53 | **Robotics: RT-2 / OpenVLA / PI0** | 2024 | Robotics | 2402.19460 |

---

## 📋 Phase 9: Systems & Infrastructure (5 papers)

| # | Paper | Year | Category | arXiv |
|---|-------|------|----------|-------|
| 54 | **vLLM: Easy, Fast, Cheap LLM Serving** | 2023 | Serving | 2307.08691 |
| 55 | **SGLang: Structured Generation Language** | 2023 | Serving | 2310.18558 |
| 56 | **DeepSpeed / ZeRO-3 / ZeRO-Infinity** | 2023 | Training | 2306.11938 |
| 57 | **Megatron-LM / Transformer Engine** | 2023 | Training | 2305.19268 |
| 58 | **KV Cache Compression: H2O / SnapKV** | 2024 | Inference | 2403.14098 |

---

## 🚀 Implementation Status Tracker

| Paper | Status | Location | Notes |
|-------|--------|----------|-------|
| LLaMA | ✅ Complete | `paper_implementations/05_transformers_llm/llama/` | paper.yaml, llama.py, test_llama.py, README.md |
| LLaMA 2 | ✅ Complete | `paper_implementations/05_transformers_llm/llama2/` | paper.yaml, llama2.py, test_llama2.py, README.md |
| Mistral 7B | ✅ Complete | `paper_implementations/05_transformers_llm/mistral/` | paper.yaml, mistral.py, test_mistral.py, README.md |
| Mixtral of Experts | ✅ Complete | `paper_implementations/05_transformers_llm/mixtral/` | paper.yaml, mixtral.py, test_mixtral.py, README.md |
| Mamba | ✅ Complete | `paper_implementations/05_transformers_llm/mamba/` | paper.yaml, mamba.py, test_mamba.py, README.md |
| DeepSeekMath (GRPO) | ✅ Complete | `paper_implementations/05_transformers_llm/deepseekmath/` | paper.yaml, deepseekmath.py, test_deepseekmath.py, README.md |

**Sprint completion pass:** see [`docs/SPRINT_STATUS.md`](docs/SPRINT_STATUS.md) for the full sprint by-sprint audit and remaining backlog. 26 new papers were added across sprints 2–8 (AdamW, LayerNorm/RMSNorm, Xavier/He init, Seq2Seq+Bahdanau, GPT-mini, BERT completion, DPO, RAG, CoT+Self-Consistency, ReAct, Reflexion, Tree-of-Thoughts, VAE, DDPM, CLIP, ViT, GCN, GAT, GraphSAGE, FGSM, PGD, Double DQN, Dueling DQN, Double Descent, Scaling Laws, PatchTST).
| ... | | | |

---

## 📁 Repo Structure for New Papers

```
paper_implementations/
├── 05_transformers_llm/
│   ├── llama/
│   │   ├── paper.yaml
│   │   ├── llama.py
│   │   ├── test_llama.py
│   │   ├── examples/
│   │   └── README.md
│   ├── llama2/
│   ├── mistral/
│   ├── mixtral/
│   └── mamba/
├── 02_deep_learning_foundations/
│   └── mamba/ (or new architecture category)
├── 07_generative_models/
│   ├── sdxl/
│   ├── sd3/
│   ├── dit/
│   └── flow_matching/
├── 06_vision_transformers/
│   ├── sam/
│   ├── dinov2/
│   └── depth_anything/
├── 08_self_supervised/
│   └── multimodal/
│       ├── llava/
│       ├── qwen_vl/
│       └── nvila/
├── 16_rl_trading/
│   └── finllm/
│       ├── fingpt/
│       └── instruct_fingpt/
└── 11_adversarial_robustness/
    └── alignment/
        ├── kto/
        └── dpo/
```

---

## ✅ Next Steps

1. **Start Phase 1** - Implement LLaMA, LLaMA 2, Mistral 7B, Mixtral, Mamba
2. Each paper gets: `paper.yaml`, implementation, tests, examples, README
3. Follow existing patterns in `paper_implementations/`
4. Use `paper_implementations/_template/` as starting point
5. Add to appropriate category folder

---

## 📅 Timeline

| Week | Phase | Papers |
|------|-------|--------|
| 1 | Phase 1 | 5 Foundation LLMs |
| 2 | Phase 2 | 8 Training & Efficiency |
| 3 | Phase 3 | 8 Open LLMs 2024 |
| 4 | Phase 4 | 6 Vision |
| 5 | Phase 5 | 8 Generative |
| 6 | Phase 6 | 6 Multimodal |
| 7 | Phase 7 | 5 Reasoning/Alignment |
| 8 | Phase 8 | 7 Specialized |
| 9 | Phase 9 | 5 Systems |

**Total: ~58 papers over 9 weeks**

---

*Last updated: 2025*
*Source: ML-Quant papers, arXiv, Papers with Code, Semantic Scholar*