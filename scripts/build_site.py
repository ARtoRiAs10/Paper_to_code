#!/usr/bin/env python3
"""
Static documentation website builder (labml.ai-style annotated docs).

Generates ``site/`` from ``paper_implementations/*/paper.yaml``:
  - ``site/index.html``            searchable, field-grouped paper grid
  - ``site/benchmarks.html``       benchmark results table
  - ``site/<field>/<slug>.html``   annotated paper page:
        metadata, pivotal shift, LaTeX key equations, annotated code
        (code + docstring explanation side-by-side), benchmark row, README.
  - ``site/assets/{style.css,app.js}``

Usage:
    python scripts/build_site.py
    python scripts/build_site.py --out site
"""
from __future__ import annotations

import argparse
import ast
import html
import json
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

ROOT = Path(__file__).parent.parent
PAPER_DIR = ROOT / "paper_implementations"
BENCH_JSON = ROOT / "benchmarks" / "results" / "summary.json"
NEXT_STEPS_DIR = ROOT / "next_steps"
EVAL_JSON = ROOT / "benchmarks" / "results" / "eval_summary.json"
EXERCISES_DIR = NEXT_STEPS_DIR / "exercises" / "agentic"

FIELD_TITLES = {
    "01_classic_ml": "Classic ML",
    "02_deep_learning_foundations": "Deep Learning Foundations",
    "03_cnn": "CNN Architectures",
    "04_rnn_sequence": "RNN / Sequence Models",
    "05_transformers_llm": "Transformers & LLMs",
    "06_vision_transformers": "Vision Transformers",
    "07_generative_models": "Generative Models",
    "08_self_supervised": "Self-Supervised Learning",
    "09_graph_neural_networks": "Graph Neural Networks",
    "10_reinforcement_learning": "Reinforcement Learning",
    "11_adversarial_robustness": "Adversarial Robustness",
    "12_efficient_compression": "Efficient AI / Compression",
    "13_multimodal": "Multimodal",
    "14_speech_audio": "Speech & Audio",
    "15_time_series": "Time Series",
    "16_rl_trading": "RL for Trading",
    "17_theory_analysis": "Theory & Analysis",
}

# Key equations per paper path (LaTeX, rendered with MathJax)
EQUATIONS: Dict[str, List[Tuple[str, str]]] = {
    "05_transformers_llm/transformer": [
        ("Scaled dot-product attention", r"\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V"),
        ("Multi-head attention", r"\mathrm{MultiHead}(Q,K,V)=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)W^O"),
        ("Position-wise FFN", r"\mathrm{FFN}(x)=\max(0,xW_1+b_1)W_2+b_2"),
        ("Sinusoidal positional encoding", r"PE_{(pos,2i)}=\sin\!\left(pos/10000^{2i/d_{model}}\right)"),
    ],
    "05_transformers_llm/llama": [
        ("RMSNorm", r"\mathrm{RMSNorm}(x)=\frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2+\epsilon}}\odot\gamma"),
        ("SwiGLU FFN", r"\mathrm{SwiGLU}(x)=W_3\big(\mathrm{SiLU}(W_1 x)\odot W_2 x\big)"),
        ("Rotary positional embedding", r"q_m^{(R)}=q_m e^{im\theta},\quad \theta_i=10000^{-2i/d}"),
        ("Pre-norm block", r"h = x + \mathrm{Attn}(\mathrm{RMSNorm}(x)),\quad y = h + \mathrm{FFN}(\mathrm{RMSNorm}(h))"),
    ],
    "05_transformers_llm/llama2": [
        ("Grouped-Query Attention", r"Q_{h}=W^Q x,\; K_{g}=W^K x,\; V_{g}=W^V x,\quad g\in\{1,\dots,G\},\; h\in\{1,\dots,H\}"),
        ("GQA key/value head repetition", r"K_{h}=K_{\lfloor h/G\rfloor},\quad V_{h}=V_{\lfloor h/G\rfloor}"),
    ],
    "05_transformers_llm/mistral": [
        ("Sliding-window attention mask", r"M_{ij}=\begin{cases}0 & i-W < j \le i\\ -\infty & \text{otherwise}\end{cases}"),
        ("GQA with 4:1 ratio", r"H=32 \text{ query heads},\; G=8 \text{ KV heads},\; n_{rep}=H/G=4"),
        ("RoPE base", r"\theta = 10^6 \quad(\text{vs }10^4\text{ in LLaMA})"),
    ],
    "05_transformers_llm/mixtral": [
        ("Top-2 expert routing", r"y=\sum_{i=1}^{N} \mathrm{TopK}\!\left(\mathrm{softmax}(W_r x)\right)_i \cdot \mathrm{FFN}_i(x)"),
        ("Router load-balancing aux loss", r"\mathcal{L}_{aux}=\alpha\cdot \mathrm{KL}\!\left(\frac{1}{T}\sum_t p_t\,\Big\|\, \frac{1}{N}\mathbf{1}\right)"),
        ("Active parameter ratio", r"\frac{2}{8}\text{ experts active per token} \;\Rightarrow\; \sim 13\text{B active of }46.7\text{B total}"),
    ],
        "05_transformers_llm/deepseekmath": [
        ("Group-relative advantage", r"A_i = \frac{r_i - \mathrm{mean}(r_1,\dots,r_G)}{\mathrm{std}(r_1,\dots,r_G)}"),
        ("Clipped GRPO objective", r"J_{GRPO}(\theta)=\mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\min\!\left(r_{i,t}A_{i,t},\operatorname{clip}(r_{i,t},1-\epsilon,1+\epsilon)A_{i,t}\right)-\beta D_{KL}(\pi_\theta\,\|\,\pi_{ref})\right]"),
        ("Probability ratio", r"r_{i,t}=\frac{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t}\mid q,o_{i,<t})}"),
        ("Unbiased k3 KL estimator", r"D_{KL}=\frac{\pi_{ref}}{\pi_\theta}-\log\frac{\pi_{ref}}{\pi_\theta}-1"),
    ],
"05_transformers_llm/mamba": [
        ("Continuous SSM", r"h'(t)=A\,h(t)+B\,u(t),\quad y(t)=C\,h(t)+D\,u(t)"),
        ("Discretization", r"\bar{A}=\exp(\Delta A),\quad \bar{B}=\Delta B"),
        ("Selective (S6) parameters", r"\Delta=\mathrm{softplus}(W_\Delta x),\quad B,B_{in}=W_B x,\quad C=C_{in}=W_C x"),
        ("Recurrence", r"h_t=\bar{A}_t h_{t-1}+\bar{B}_t u_t,\quad y_t=C_t h_t + D u_t"),
    ],
    "03_cnn/resnet": [
        ("Residual learning", r"y = \mathcal{F}(x,\{W_i\}) + x"),
        ("If dimensions mismatch", r"y = \mathcal{F}(x,\{W_i\}) + W_s x"),
        ("Pre-activation bottleneck", r"x_{l+1}=x_l+\mathcal{F}(x_l,\{W_i\})"),
    ],
    "03_cnn/vgg": [
        ("Receptive field with 3x3 convs", r"r_{\text{stack}} = r_{\text{prev}} + (k-1)\prod_{i<j}s_i"),
        ("VGG conv stack", r"3\times3 \text{ convs, stride }1,\; \text{max-pool }2\times2,\; \text{softmax head}"),
    ],
    "03_cnn/densenet": [
        ("Dense connectivity", r"x_l = H_l([x_0,x_1,\dots,x_{l-1}])"),
        ("Bottleneck-dense-transition", r"H_l = \text{BN-ReLU-Conv}(3\!\times\!3)\circ\text{BN-ReLU-Conv}(1\!\times\!1)"),
    ],
    "03_cnn/inception": [
        ("Inception branch concat", r"y = \mathrm{Concat}\big(\mathrm{Conv}_{1\times1}(x), \mathrm{Conv}_{3\times3}(x), \mathrm{Conv}_{5\times5}(x), \mathrm{Pool}(x)\big)"),
    ],
    "03_cnn/mobilenetv2": [
        ("Inverted residual + linear bottleneck", r"y = x + \mathrm{Conv}_{1\times1}\big(\mathrm{DWConv}_{3\times3}(\mathrm{Conv}_{1\times1}(x))\big)"),
        ("Expansion factor", r"t = 6\;\Rightarrow\; \text{expand } C \to 6C \to 6C\ (\text{depthwise}) \to C"),
    ],
    "03_cnn/unet": [
        ("Contracting / expanding path", r"x_{l} = \mathrm{Up}(x_{l+1}) \oplus [\mathrm{Conv}_{3\times3}]^2(\mathrm{Down}(x_{l-1}))"),
    ],
    "02_deep_learning_foundations/lstm": [
        ("LSTM gates", r"f_t=\sigma(W_f[h_{t-1},x_t]+b_f),\quad i_t=\sigma(W_i[h_{t-1},x_t]+b_i)"),
        ("Cell update", r"c_t=f_t\odot c_{t-1}+i_t\odot\tilde{c}_t,\quad \tilde{c}_t=\tanh(W_c[h_{t-1},x_t]+b_c)"),
        ("Output", r"h_t=o_t\odot\tanh(c_t),\quad o_t=\sigma(W_o[h_{t-1},x_t]+b_o)"),
    ],
    "02_deep_learning_foundations/gru": [
        ("Reset & update gates", r"r_t=\sigma(W_r[h_{t-1},x_t]),\quad z_t=\sigma(W_z[h_{t-1},x_t])"),
        ("Candidate & state", r"\tilde{h}_t=\tanh(W_h[r_t\odot h_{t-1},x_t]),\quad h_t=(1-z_t)\odot h_{t-1}+z_t\odot\tilde{h}_t"),
    ],
    "02_deep_learning_foundations/batchnorm": [
        ("Batch normalization", r"\hat{x}_i=\frac{x_i-\mu_B}{\sqrt{\sigma_B^2+\epsilon}},\quad y_i=\gamma\hat{x}_i+\beta"),
    ],
    "12_efficient_compression/lora": [
        ("LoRA weight update", r"W = W_0 + \Delta W = W_0 + BA,\quad B\in\mathbb{R}^{d\times r},\; A\in\mathbb{R}^{r\times k},\; r\ll\min(d,k)"),
        ("Forward pass", r"h = W_0 x + \frac{\alpha}{r}BAx"),
        ("Parameter reduction", r"|BA| = r(d+k) \ll dk"),
    ],
    "12_efficient_compression/qlora": [
        ("NF4 quantization", r"w_{q}=\arg\min_{v\in\mathcal{Q}_{NF4}} |w-v|,\quad \mathcal{Q}_{NF4}=\{16\text{ quantile levels}\}"),
        ("Double quantization", r"y^{FP16}=W^{NF4}\cdot \mathrm{absmax}(W),\quad \mathrm{absmax}^{FP8}=\mathrm{quant}(\mathrm{absmax})"),
        ("QLoRA forward", r"h = \mathrm{dequant}(W^{NF4})x + \frac{\alpha}{r}BAx"),
    ],
    "12_efficient_compression/flash_attention_2": [
        ("Tiled attention with online softmax", r"m_i^{(j)}=\max\big(m_i^{(j-1)},\max_k S_{ik}\big)"),
        ("Online output update", r"O_i^{(j)}=e^{m_i^{(j-1)}-m_i^{(j)}}O_i^{(j-1)}+e^{S_{ij}-m_i^{(j)}}V_j"),
        ("Memory complexity", r"O(N\cdot B_{block}) \text{ instead of } O(N^2)"),
    ],
    "12_efficient_compression/ring_attention": [
        ("Blockwise attention update", r"O_i \leftarrow \mathrm{diag}(e^{m_i-m_i'})O_i + e^{S_{ij}-m_i'}V_j"),
        ("Ring communication", r"K^{(t+1)}_{i}=\mathrm{send\_recv}\big(K^{(t)}_{i-1}\big)"),
    ],
    "12_efficient_compression/mixture_of_depths": [
        ("Top-k token routing", r"r_l=\mathrm{TopK}\big(\mathrm{gate}(x_l),\; k=\lfloor C\cdot T\rfloor\big)"),
        ("MoD block output", r"y_l = \begin{cases}\mathrm{Block}(x_l) & \text{if selected}\\ x_l & \text{otherwise}\end{cases}"),
    ],
    "12_efficient_compression/bitnet": [
        ("1-bit / ternary weight quantization", r"\tilde{W}=\mathrm{sign}(W)\;\;(\text{b1.58: }\mathrm{clip}(W/\bar{\alpha},-1,1)\text{ rounded})"),
        ("8-bit activation quantization", r"\tilde{x}=\mathrm{round}(x\cdot 127/\mathrm{absmax}(x))"),
        ("BitLinear forward", r"y=\frac{\|\alpha\|}{\|\beta\|}\cdot \tilde{x}\tilde{W}^\top"),
    ],
    "12_efficient_compression/dora": [
        ("Magnitude-direction decomposition", r"W = m\cdot \frac{V}{\|V\|_c},\quad m\in\mathbb{R}^{1\times k},\; V\in\mathbb{R}^{d\times k}"),
        ("DoRA update", r"W' = m\cdot\frac{W_0+BA}{\|W_0+BA\|_c}"),
    ],
    "07_generative_models/gan": [
        ("Minimax game", r"\min_G\max_D V(D,G)=\mathbb{E}_{x\sim p_{data}}[\log D(x)]+\mathbb{E}_{z\sim p_z}[\log(1-D(G(z)))]"),
    ],
    "08_self_supervised/word2vec": [
        ("Skip-gram objective", r"\frac{1}{T}\sum_{t=1}^{T}\sum_{-c\le j\le c,j\ne0}\log p(w_{t+j}\mid w_t)"),
        ("Softmax probability", r"p(w_O\mid w_I)=\frac{\exp(v'_{w_O}{}^\top v_{w_I})}{\sum_{w=1}^{W}\exp(v'_w{}^\top v_{w_I})}"),
    ],
    "10_reinforcement_learning/value_based/dqn": [
        ("DQN loss", r"L(\theta)=\mathbb{E}_{(s,a,r,s')\sim\mathcal{D}}\big[(r+\gamma\max_{a'}Q(s',a';\theta^-)-Q(s,a;\theta))^2\big]"),
        ("Epsilon-greedy action", r"a=\begin{cases}\arg\max_a Q(s,a;\theta) & p=1-\epsilon\\ \text{random} & p=\epsilon\end{cases}"),
    ],
    "10_reinforcement_learning/policy_gradient/ppo": [
        ("PPO clipped objective", r"L^{CLIP}(\theta)=\mathbb{E}_t\big[\min(r_t(\theta)\hat{A}_t,\;\mathrm{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat{A}_t)\big]"),
        ("Probability ratio", r"r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{old}}(a_t\mid s_t)}"),
    ],
    "02_deep_learning_foundations/adamw": [
        ("Adam update", r"\theta_t=\theta_{t-1}-\eta\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}"),
        ("AdamW decoupled weight decay", r"\theta_t=\theta_{t-1}-\eta\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}-\eta\lambda\theta_{t-1}"),
    ],
    "02_deep_learning_foundations/layernorm_rmsnorm": [
        ("LayerNorm", r"\mathrm{LN}(x)=\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta"),
        ("RMSNorm", r"\mathrm{RMSNorm}(x)=\gamma\odot\frac{x}{\sqrt{\frac{1}{d}\sum_i x_i^2+\epsilon}}"),
    ],
    "02_deep_learning_foundations/init_schemes": [
        ("Xavier (Glorot) init", r"\mathrm{Var}(W)=\frac{2}{n_{in}+n_{out}}"),
        ("He (Kaiming) init", r"\mathrm{Var}(W)=\frac{2}{n_{in}}\quad(\text{ReLU})"),
    ],
    "04_rnn_sequence/seq2seq_bahdanau": [
        ("Bahdanau attention score", r"e_{tj}=v^\top\tanh(W_1 s_{t-1}+W_2 h_j)"),
        ("Attention weights & context", r"\alpha_{tj}=\frac{\exp(e_{tj})}{\sum_k\exp(e_{tk})},\quad c_t=\sum_j\alpha_{tj} h_j"),
    ],
    "05_transformers_llm/gpt_mini": [
        ("Autoregressive likelihood", r"\mathcal{L}(\theta)=\sum_t \log p_\theta(x_t\mid x_{<t})"),
        ("Causal attention mask", r"M_{ij}=0\text{ if }j\le i,\; -\infty\text{ otherwise}"),
    ],
    "05_transformers_llm/dpo": [
        ("DPO objective", r"\mathcal{L}_{DPO}=-\log\sigma\!\left(\beta\left[\log\frac{\pi_\theta(y_w)}{\pi_{ref}(y_w)}-\log\frac{\pi_\theta(y_l)}{\pi_{ref}(y_l)}\right]\right)"),
    ],
    "05_transformers_llm/rag": [
        ("Retrieval score", r"s(q,d)=\frac{q^\top d}{\|q\|\,\|d\|}\quad\text{(TF-IDF cosine)}"),
        ("RAG marginalisation", r"p(y\mid x)=\sum_{z\in\mathrm{top}\text{-}k} p_\eta(z\mid x)\,p_\theta(y\mid x,z)"),
    ],
    "10_reinforcement_learning/agentic_llm/cot_self_consistency": [
        ("Self-consistency vote", r"\hat{a}=\arg\max_{a}\sum_{i=1}^{k}\mathbb{1}[\text{answer}_i=a]"),
    ],
    "10_reinforcement_learning/agentic_llm/react": [
        ("ReAct step", r"\text{Thought}_t \rightarrow \text{Action}_t \rightarrow \text{Observation}_t"),
    ],
    "10_reinforcement_learning/agentic_llm/reflexion": [
        ("Reflexion memory", r"a_{t+1}=\pi_\theta(q,\,[r_0,\dots,r_{t-1}]),\quad r_t=\mathrm{reflect}(a_t,\text{feedback}_t)"),
    ],
    "10_reinforcement_learning/agentic_llm/tree_of_thoughts": [
        ("ToT beam search", r"B_t=\mathrm{TopK}_{s\in\mathcal{C}(B_{t-1})}\,V(s)"),
    ],
    "07_generative_models/vae": [
        ("ELBO", r"\log p(x)\ge \mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]-D_{KL}(q_\phi(z\mid x)\|p(z))"),
        ("Reparameterisation", r"z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon,\quad\epsilon\sim\mathcal{N}(0,I)"),
    ],
    "07_generative_models/ddpm": [
        ("Forward diffusion", r"q(x_t\mid x_0)=\mathcal{N}\!\left(\sqrt{\bar{\alpha}_t}x_0,\,(1-\bar{\alpha}_t)I\right)"),
        ("Training objective", r"\mathcal{L}=\mathbb{E}_{t,x_0,\epsilon}\big[\|\epsilon-\epsilon_\theta(x_t,t)\|^2\big]"),
        ("Reverse mean", r"\mu_\theta(x_t,t)=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\epsilon_\theta(x_t,t)\right)"),
    ],
    "08_self_supervised/clip": [
        ("Symmetric contrastive loss", r"\mathcal{L}=\frac{1}{2}\left(\mathrm{CE}(\tau I\hat{T}^\top,\text{diag})+\mathrm{CE}(\tau T\hat{I}^\top,\text{diag})\right)"),
    ],
    "06_vision_transformers/vit": [
        ("Patch embedding", r"x_p = E\,\mathrm{unfold}(x)+E_{pos},\quad x_{\text{cls}}\in\mathbb{R}^{1\times D}"),
        ("Classification head", r"y=\mathrm{MLP}(\mathrm{LN}(x_{\text{cls}}^{(L)}))"),
    ],
    "09_graph_neural_networks/gcn": [
        ("GCN propagation", r"H^{(l+1)}=\sigma\!\left(\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}H^{(l)}W^{(l)}\right),\quad\tilde{A}=A+I"),
    ],
    "09_graph_neural_networks/gat": [
        ("GAT attention", r"\alpha_{ij}=\frac{\exp(\mathrm{LeakyReLU}(a^\top[Wh_i\|Wh_j]))}{\sum_{k\in\mathcal{N}(i)}\exp(\mathrm{LeakyReLU}(a^\top[Wh_i\|Wh_k]))}"),
    ],
    "09_graph_neural_networks/graphsage": [
        ("GraphSAGE update", r"h_i'=\sigma\!\left(W_1 h_i+W_2\cdot\mathrm{mean}_{j\in\mathcal{N}(i)} h_j\right)"),
    ],
    "11_adversarial_robustness/fgsm": [
        ("FGSM perturbation", r"x_{adv}=x+\epsilon\,\mathrm{sign}(\nabla_x\mathcal{L}(f(x),y))"),
    ],
    "11_adversarial_robustness/pgd": [
        ("PGD update", r"x^{t+1}=\Pi_{\|x-x_0\|_\infty\le\epsilon}\!\left(x^t+\alpha\,\mathrm{sign}(\nabla_x\mathcal{L}(f(x^t),y))\right)"),
        ("Robust training", r"\min_\theta\mathbb{E}_{(x,y)}\left[\max_{\|\delta\|_\infty\le\epsilon}\mathcal{L}(f_\theta(x+\delta),y)\right]"),
    ],
    "10_reinforcement_learning/value_based/double_dqn": [
        ("Double DQN target", r"y=r+\gamma(1-d)\,Q_{\theta^-}\!\left(s',\arg\max_{a'}Q_\theta(s',a')\right)"),
    ],
    "10_reinforcement_learning/value_based/dueling_dqn": [
        ("Dueling decomposition", r"Q(s,a)=V(s)+A(s,a)-\frac{1}{|\mathcal{A}|}\sum_{a'}A(s,a')"),
    ],
    "17_theory_analysis/double_descent": [
        ("Double-descent curve", r"\text{test error peaks at }p\approx n\text{ (interpolation) and falls for }p>n"),
    ],
    "17_theory_analysis/scaling_laws": [
        ("Power-law scaling", r"L(N)=a N^{-\alpha}+\epsilon"),
        ("Compute constraint", r"C\approx 6ND\;\Rightarrow\;N^*\propto C^{\frac{\alpha_D}{\alpha_N+\alpha_D}},\;D^*\propto C^{\frac{\alpha_N}{\alpha_N+\alpha_D}}"),
    ],
    "15_time_series/patchtst": [
        ("Patch tokenisation", r"\text{patches}=\mathrm{unfold}(x,\text{patch\_len},\text{stride}),\quad tokens=W_p\,\text{patches}+W_{pos}"),
        ("Forecast head", r"\hat{y}=\mathrm{Linear}(\mathrm{Flatten}(\mathrm{Encoder}(tokens)))"),
    ],
}


# ============================================================
# Discovery
# ============================================================

def discover_papers() -> List[dict]:
    papers = []
    for yml in sorted(PAPER_DIR.rglob("paper.yaml")):
        if "__pycache__" in str(yml):
            continue
        d = yml.parent
        try:
            meta = yaml.safe_load(open(yml)) or {}
        except Exception:
            continue
        rel = str(d.relative_to(PAPER_DIR))
        field = rel.split("/")[0]
        if field.startswith("_"):
            continue
        slug = d.name
        papers.append({
            "dir": d,
            "rel": rel,
            "field": field,
            "slug": slug,
            "meta": meta,
            "title": meta.get("paper", {}).get("title", slug),
            "year": meta.get("paper", {}).get("year", ""),
            "authors": meta.get("paper", {}).get("authors", []) or [],
            "venue": meta.get("paper", {}).get("venue", ""),
            "arxiv": meta.get("paper", {}).get("arxiv", ""),
            "shift": meta.get("paper", {}).get("pivotal_shift", ""),
            "keywords": meta.get("paper", {}).get("keywords", []) or [],
            "status": meta.get("implementation", {}).get("status", "planned"),
            "framework": meta.get("implementation", {}).get("framework", ""),
        })
    return papers


def pick_primary_source(paper_dir: Path) -> Optional[Path]:
    """Choose the most representative source file to annotate."""
    slug = paper_dir.name
    candidates = [
        paper_dir / "model.py",
        paper_dir / f"{slug}.py",
    ]
    for c in candidates:
        if c.exists():
            return c

    # names like ada_boost.py for adaboost, etc.
    py_files = [p for p in paper_dir.glob("*.py")
                if not p.name.startswith(("test_", "__init__"))
                and not p.name.startswith(("train", "eval", "benchmark", "inference", "config"))]
    if not py_files:
        py_files = [p for p in paper_dir.glob("*.py") if not p.name.startswith(("test_", "__init__"))]
    if not py_files:
        # nested (e.g., RL value_based/dqn)
        for child in paper_dir.iterdir():
            if child.is_dir():
                nested = pick_primary_source(child)
                if nested:
                    return nested
        return None
    # pick the largest file that defines a class
    scored = sorted(py_files, key=lambda p: (("class " in p.read_text(errors="ignore")), p.stat().st_size), reverse=True)
    return scored[0]


# ============================================================
# Source annotation (AST based)
# ============================================================

def annotate_source(path: Path) -> List[dict]:
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return []
    lines = src.splitlines()
    blocks: List[dict] = []
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return [{"kind": "code", "name": path.name, "doc": "", "comments": [], "code": src, "start": 1}]

    def make_block(node, kind):
        start = getattr(node, "lineno", 1)
        end = getattr(node, "end_lineno", start)
        code = "\n".join(lines[start - 1:end])
        doc = ast.get_docstring(node) or ""
        comments = []
        for ln in lines[start - 1:end]:
            m = re.match(r"\s*#\s*(.+)$", ln)
            if m and "===" not in m.group(1) and len(m.group(1).strip()) > 3:
                comments.append(m.group(1).strip())
        return {
            "kind": kind,
            "name": getattr(node, "name", "block"),
            "doc": doc,
            "comments": comments,
            "code": code,
            "start": start,
        }

    # module docstring as intro
    module_doc = ast.get_docstring(tree) or ""
    if module_doc:
        blocks.append({"kind": "intro", "name": "Module overview", "doc": module_doc,
                       "comments": [], "code": "", "start": 1})

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            blocks.append(make_block(node, "class"))
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    blocks.append(make_block(child, "method"))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            blocks.append(make_block(node, "function"))

    if not blocks:
        blocks.append({"kind": "code", "name": path.name, "doc": "",
                       "comments": [], "code": src, "start": 1})
    return blocks


# ============================================================
# Minimal markdown renderer
# ============================================================

def md_to_html(text: str) -> str:
    if not text:
        return ""
    out = []
    in_code = False
    code_buf = []
    for line in text.splitlines():
        if line.strip().startswith("```"):
            if in_code:
                out.append("<pre class='md-code'><code>" + html.escape("\n".join(code_buf)) + "</code></pre>")
                code_buf = []
                in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_buf.append(line)
            continue
        s = line.rstrip()
        if not s:
            out.append("")
            continue
        if s.startswith("### "):
            out.append(f"<h4>{inline_md(s[4:])}</h4>")
        elif s.startswith("## "):
            out.append(f"<h3>{inline_md(s[3:])}</h3>")
        elif s.startswith("# "):
            out.append(f"<h2>{inline_md(s[2:])}</h2>")
        elif s.startswith("- ") or s.startswith("* "):
            out.append(f"<li>{inline_md(s[2:])}</li>")
        elif re.match(r"^\|.*\|$", s):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(re.match(r"^:?-+:?$", c) for c in cells):
                continue
            out.append("<tr>" + "".join(f"<td>{inline_md(c)}</td>" for c in cells) + "</tr>")
        else:
            out.append(f"<p>{inline_md(s)}</p>")
    if in_code:
        out.append("<pre class='md-code'><code>" + html.escape("\n".join(code_buf)) + "</code></pre>")
    # wrap consecutive li/tr
    html_out = "\n".join(out)
    html_out = re.sub(r"(<li>.*?</li>\n?)+", lambda m: "<ul>" + m.group(0) + "</ul>", html_out, flags=re.S)
    html_out = re.sub(r"(<tr>.*?</tr>\n?)+", lambda m: "<table class='md-table'>" + m.group(0) + "</table>", html_out, flags=re.S)
    return html_out


def inline_md(s: str) -> str:
    s = html.escape(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    return s


# ============================================================
# HTML templates
# ============================================================

CSS = """
:root{
  --bg:#0f1220; --panel:#171a2b; --panel2:#1f2338; --text:#e6e8f0; --muted:#9aa3b8;
  --accent:#7aa2ff; --accent2:#9b7aff; --border:#2a2f49; --codebg:#121424; --ok:#4ade80; --warn:#fbbf24;
}
*{box-sizing:border-box}
body{margin:0;font-family:Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
  background:var(--bg);color:var(--text);line-height:1.6}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
.layout{display:flex;min-height:100vh}
.sidebar{width:280px;flex:0 0 280px;background:var(--panel);border-right:1px solid var(--border);
  padding:18px 14px;position:sticky;top:0;height:100vh;overflow-y:auto}
.brand{font-size:18px;font-weight:700;margin:0 0 4px}
.brand small{display:block;color:var(--muted);font-weight:400;font-size:12px}
.side-search{width:100%;margin:14px 0;padding:8px 10px;border-radius:8px;border:1px solid var(--border);
  background:var(--panel2);color:var(--text);font-size:13px}
.side-field{margin:14px 0 4px;font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
.side-link{display:block;padding:5px 8px;border-radius:6px;color:var(--text);font-size:13px;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.side-link:hover{background:var(--panel2);text-decoration:none}
.side-link.active{background:linear-gradient(90deg,rgba(122,162,255,.18),transparent);color:var(--accent)}
.main{flex:1;min-width:0;padding:28px 42px 80px;max-width:1180px}
.hero{padding:40px 0 20px}
.hero h1{font-size:38px;margin:0 0 10px;background:linear-gradient(90deg,var(--accent),var(--accent2));
  -webkit-background-clip:text;background-clip:text;color:transparent}
.hero p{color:var(--muted);font-size:16px;max-width:760px}
.stats{display:flex;gap:14px;flex-wrap:wrap;margin:22px 0}
.stat{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:14px 18px;min-width:130px}
.stat b{font-size:24px;display:block}
.stat span{color:var(--muted);font-size:12px}
.search-box{width:100%;max-width:520px;padding:12px 14px;border-radius:10px;border:1px solid var(--border);
  background:var(--panel);color:var(--text);font-size:15px;margin:10px 0 26px}
.field-section{margin:30px 0 10px}
.field-section h2{font-size:20px;margin:0 0 12px;border-left:3px solid var(--accent);padding-left:10px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:14px}
.card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:14px 16px;
  transition:transform .12s,border-color .12s;display:block;color:var(--text)}
.card:hover{transform:translateY(-2px);border-color:var(--accent);text-decoration:none}
.card .meta{display:flex;justify-content:space-between;color:var(--muted);font-size:11px;margin-bottom:6px}
.card h3{font-size:15px;margin:0 0 6px;line-height:1.35}
.card p{font-size:12px;color:var(--muted);margin:0;display:-webkit-box;-webkit-line-clamp:2;
  -webkit-box-orient:vertical;overflow:hidden}
.badge{display:inline-block;font-size:10px;padding:2px 7px;border-radius:999px;border:1px solid var(--border);
  color:var(--muted)}
.badge.ok{color:var(--ok);border-color:rgba(74,222,128,.35)}
.badge.planned{color:var(--warn);border-color:rgba(251,191,36,.35)}
.paper-header{padding-bottom:16px;border-bottom:1px solid var(--border);margin-bottom:22px}
.paper-header h1{font-size:30px;line-height:1.25;margin:0 0 10px}
.paper-meta{color:var(--muted);font-size:13px}
.authors{font-size:13px;color:var(--muted);margin:8px 0}
.chips{display:flex;gap:6px;flex-wrap:wrap;margin-top:10px}
.chip{font-size:11px;background:var(--panel2);border:1px solid var(--border);border-radius:999px;padding:3px 9px}
.section{margin:28px 0}
.section h2{font-size:21px;margin:0 0 12px;display:flex;align-items:center;gap:8px}
.section h2::before{content:'';width:4px;height:20px;border-radius:2px;background:var(--accent)}
.shift{background:var(--panel);border:1px solid var(--border);border-left:4px solid var(--accent2);
  border-radius:10px;padding:14px 18px;color:var(--text)}
.eq{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:12px 16px;margin:10px 0}
.eq .eq-title{font-size:12px;color:var(--muted);margin-bottom:6px;text-transform:uppercase;letter-spacing:.06em}
.eq .math{font-size:17px;overflow-x:auto;padding:4px 0}
.annotated{display:flex;flex-direction:column;gap:16px}
.annot-row{display:grid;grid-template-columns:1.1fr .9fr;gap:16px;background:var(--panel);
  border:1px solid var(--border);border-radius:12px;padding:14px}
.annot-code{background:var(--codebg);border-radius:8px;padding:10px 12px;overflow-x:auto;font-size:12.5px;
  font-family:'JetBrains Mono',SFMono-Regular,Menlo,monospace;white-space:pre}
.annot-code .ln{color:#4b5277;user-select:none;display:inline-block;width:2.4em;text-align:right;margin-right:10px}
.annot-expl{font-size:13.5px;color:var(--text)}
.annot-expl h3{font-size:14px;margin:0 0 8px;color:var(--accent)}
.annot-kind{font-size:10px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);
  border:1px solid var(--border);border-radius:999px;padding:1px 7px;margin-left:8px}
.annot-expl p{margin:0 0 8px;color:var(--muted)}
.comment-list{margin:8px 0 0;padding-left:18px;color:var(--muted);font-size:12.5px}
.readme{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:16px 22px}
.readme h2{font-size:20px;margin:10px 0}
.readme h3{font-size:16px;margin:14px 0 6px}
.readme h4{font-size:14px;margin:12px 0 4px}
.readme code{background:var(--codebg);padding:1px 5px;border-radius:4px;font-size:12.5px}
.md-code{background:var(--codebg);border-radius:8px;padding:12px;overflow-x:auto;font-size:12.5px}
.md-table{border-collapse:collapse;margin:10px 0}
.md-table td{border:1px solid var(--border);padding:5px 9px;font-size:12.5px}
.bench-table{width:100%;border-collapse:collapse;background:var(--panel);border-radius:12px;overflow:hidden}
.bench-table th,.bench-table td{padding:9px 12px;border-bottom:1px solid var(--border);text-align:left;font-size:13px}
.bench-table th{background:var(--panel2);color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.06em}
.bench-wrap{overflow-x:auto;border:1px solid var(--border);border-radius:12px}
.topnav{margin-bottom:14px;font-size:13px;color:var(--muted)}
.bar{height:6px;border-radius:3px;background:linear-gradient(90deg,var(--accent),var(--accent2));min-width:2px}
.footer{margin-top:50px;color:var(--muted);font-size:12px;border-top:1px solid var(--border);padding-top:14px}
.hero3d-wrap{position:relative;margin:18px 0 8px;border:1px solid var(--border);border-radius:16px;overflow:hidden;background:radial-gradient(circle at 30% 20%,rgba(122,162,255,.16),transparent 55%),var(--panel)}
.hero3d-canvas{display:block;width:100%;height:340px}
.hero3d-fallback{display:none;width:100%;height:auto}
.hero3d-tag{position:absolute;top:12px;right:14px;font-size:10px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);border:1px solid var(--border);border-radius:999px;padding:2px 8px;background:rgba(15,18,32,.6)}
.art-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.art-grid figure{margin:0;background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:10px}
.art-grid img{width:100%;border-radius:8px;display:block}
.art-grid figcaption{color:var(--muted);font-size:12px;margin-top:8px}
.hero-cta{display:flex;gap:10px;flex-wrap:wrap;margin:14px 0 4px}
.hero-cta a{padding:8px 14px;border-radius:10px;border:1px solid var(--border);background:var(--panel);color:var(--text);font-size:13px}
.hero-cta a:hover{border-color:var(--accent);text-decoration:none;color:var(--accent)}
.ex-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px}
.ex-card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:14px 16px;display:block;color:var(--text)}
.ex-card:hover{border-color:var(--accent);text-decoration:none}
.ex-card h3{font-size:15px;margin:0 0 4px}
.ex-card .ex-meta{font-size:11px;color:var(--muted);margin-bottom:8px}
.ex-card p{font-size:12.5px;color:var(--muted);margin:0 0 8px}
.ex-step{display:inline-block;font-size:11px;color:var(--accent);border:1px solid var(--border);border-radius:999px;padding:1px 8px;margin-right:6px}
.lab-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.lab-card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:14px 16px}
.lab-card h3{font-size:14px;margin:0 0 4px}
.lab-card .lab-desc{font-size:12px;color:var(--muted);margin:0 0 10px}
.lab-btn{background:linear-gradient(90deg,var(--accent),var(--accent2));border:none;color:#0b0e1b;font-weight:700;font-size:12px;padding:6px 12px;border-radius:8px;cursor:pointer;margin-right:6px}
.lab-btn.ghost{background:var(--panel2);color:var(--text);border:1px solid var(--border)}
.lab-out{margin-top:10px;background:var(--codebg);border:1px solid var(--border);border-radius:8px;padding:10px;font-size:12px;font-family:JetBrains Mono,SFMono-Regular,Menlo,monospace;min-height:44px;overflow-x:auto}
.lab-line{margin:3px 0;color:var(--text)}
.lab-result{margin-top:6px;color:var(--ok);font-weight:600}
.lab-out code{color:var(--accent)}
.lab-out input,.lab-out textarea{background:var(--panel2);border:1px solid var(--border);color:var(--text);border-radius:6px;padding:4px 6px;font-size:12px;font-family:inherit}
.lab-row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:5px 0}
.lab-row label{font-size:11px;color:var(--muted);display:flex;gap:4px;align-items:center}
.lab-row input{width:70px}
.tag{display:inline-block;font-size:10px;color:var(--muted);border:1px solid var(--border);border-radius:4px;padding:0 5px;margin-right:6px}
.muted{color:var(--muted)}
.tot-grid{display:grid;grid-template-columns:repeat(5,1fr);gap:4px;margin:8px 0;max-width:300px}
.tot-cell{font-size:9px;text-align:center;padding:6px 0;border-radius:5px;background:var(--panel2);color:var(--muted);border:1px solid var(--border)}
.tot-cell.start{color:var(--accent);border-color:var(--accent)}
.tot-cell.goal{color:var(--warn);border-color:var(--warn)}
.tot-cell.path{background:linear-gradient(135deg,rgba(122,162,255,.35),rgba(155,122,255,.25));color:var(--text)}
@media(max-width:960px){
  .sidebar{display:none}
  .main{padding:18px 16px 60px}
  .annot-row{grid-template-columns:1fr}
  .lab-grid,.art-grid{grid-template-columns:1fr}
}
"""


HERO3D_JS = """
(function(){
  const canvas = document.getElementById('hero3d');
  if(!canvas || !window.THREE) return;
  const renderer = new THREE.WebGLRenderer({canvas, antialias:true, alpha:true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, 1.9, 0.1, 100);
  camera.position.set(0, 2.2, 8.5);
  camera.lookAt(0, 0, 0);

  // Glowing neural network: layered 3D nodes + edges
  const layers = [4, 6, 6, 4, 3];
  const group = new THREE.Group();
  const nodes = [];
  const palette = [0x7aa2ff, 0x9b7aff, 0xff7ab6, 0x20c6a5];
  layers.forEach((n, li) => {
    const x = (li - (layers.length - 1) / 2) * 1.7;
    for (let i = 0; i < n; i++) {
      const y = (i - (n - 1) / 2) * 0.75;
      const z = Math.sin(i * 1.7 + li) * 0.55;
      const r = 0.085 + (i % 3) * 0.02;
      const geo = new THREE.SphereGeometry(r, 16, 16);
      const mat = new THREE.MeshBasicMaterial({color: palette[(li + i) % palette.length]});
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(x, y, z);
      group.add(mesh);
      nodes.push({mesh, li, i, base: 0.085 + (i % 3) * 0.02});
    }
  });
  // Edges between adjacent layers
  for (let li = 0; li < layers.length - 1; li++) {
    const from = nodes.filter(n => n.li === li);
    const to = nodes.filter(n => n.li === li + 1);
    for (let a = 0; a < from.length; a++) {
      for (let b = 0; b < to.length; b++) {
        if ((a + b + li) % 2 !== 0) continue;
        const pts = [from[a].mesh.position.clone(), to[b].mesh.position.clone()];
        const geo = new THREE.BufferGeometry().setFromPoints(pts);
        const mat = new THREE.LineBasicMaterial({color: 0x7aa2ff, transparent:true, opacity:0.18});
        group.add(new THREE.Line(geo, mat));
      }
    }
  }
  // Orbiting ring of particles
  const ring = new THREE.Group();
  for (let i = 0; i < 70; i++) {
    const ang = (i / 70) * Math.PI * 2;
    const rad = 4.6 + Math.sin(i * 0.7) * 0.3;
    const m = new THREE.Mesh(new THREE.SphereGeometry(0.025, 8, 8),
      new THREE.MeshBasicMaterial({color: 0x9b7aff, transparent:true, opacity:0.7}));
    m.position.set(Math.cos(ang) * rad, Math.sin(i * 1.3) * 0.7, Math.sin(ang) * rad);
    ring.add(m);
  }
  group.add(ring);
  scene.add(group);

  function resize(){
    const w = canvas.clientWidth || 800;
    const h = canvas.clientHeight || 360;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  window.addEventListener('resize', resize);
  resize();

  let t = 0;
  function animate(){
    requestAnimationFrame(animate);
    t += 0.005;
    group.rotation.y = Math.sin(t) * 0.35;
    group.rotation.x = Math.sin(t * 0.7) * 0.12;
    ring.rotation.y += 0.004;
    nodes.forEach((n, idx) => {
      const s = 1 + 0.25 * Math.sin(t * 4 + idx);
      n.mesh.scale.setScalar(s);
    });
    renderer.render(scene, camera);
  }
  animate();
})();
"""

APP_JS = """
(function(){
  const input = document.getElementById('paper-search');
  if(input){
    input.addEventListener('input', function(){
      const q = this.value.toLowerCase();
      document.querySelectorAll('[data-search]').forEach(el=>{
        const txt = el.getAttribute('data-search').toLowerCase();
        el.style.display = txt.includes(q) ? '' : 'none';
      });
      document.querySelectorAll('.field-section').forEach(sec=>{
        const visible = Array.from(sec.querySelectorAll('[data-search]')).some(e=>e.style.display!=='none');
        sec.style.display = visible ? '' : 'none';
      });
    });
  }
  const toggle = document.getElementById('theme-toggle');
  if(toggle){
    toggle.addEventListener('click', ()=>{
      document.body.classList.toggle('light');
    });
  }
})();
"""


def esc(s: str) -> str:
    return html.escape(str(s))


def page_shell(title: str, body: str, sidebar: str, root_prefix: str, extra_scripts: str = "") -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)} · Paper to Code</title>
<link rel="stylesheet" href="{root_prefix}assets/style.css">
<script>
window.MathJax = {{
  tex: {{ inlineMath: [['$','$']], displayMath: [['$$','$$']] }},
  svg: {{ fontCache: 'global' }}
}};
</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
{extra_scripts}
</head>
<body>
<div class="layout">
  <aside class="sidebar">{sidebar}</aside>
  <main class="main">
    {body}
    <div class="footer">Paper to Code · static annotated documentation · generated by scripts/build_site.py</div>
  </main>
</div>
<script src="{root_prefix}assets/app.js"></script>
</body>
</html>
"""


def build_sidebar(papers: List[dict], prefix: str, active_rel: Optional[str] = None) -> str:
    by_field: Dict[str, List[dict]] = {}
    for p in papers:
        by_field.setdefault(p["field"], []).append(p)
    parts = [
        f'<div class="brand"><img src="{prefix}assets/art/logo.svg" width="30" height="30" alt="" style="vertical-align:middle;margin-right:8px"/>Paper to Code<small>Annotated paper implementations</small></div>',
        '<a class="side-link" href="' + prefix + 'index.html">🏠 Home</a>',
        '<a class="side-link" href="' + prefix + 'benchmarks.html">📊 Benchmarks</a>',
        '<a class="side-link" href="' + prefix + 'roadmap.html">🗺️ Roadmap</a>',
        '<a class="side-link" href="' + prefix + 'exercises.html">🧪 Agentic Lab</a>',
        '<a class="side-link" href="' + prefix + 'evaluation.html">📋 Evaluation</a>',
    ]
    for field in sorted(by_field):
        title = FIELD_TITLES.get(field, field)
        parts.append(f'<div class="side-field">{esc(title)}</div>')
        for p in sorted(by_field[field], key=lambda x: (x["year"] or 0, x["slug"])):
            href = f'{prefix}{p["field"]}/{p["slug"]}.html'
            cls = "side-link active" if p["rel"] == active_rel else "side-link"
            parts.append(f'<a class="{cls}" href="{href}">{esc(p["title"])}</a>')
    return "\n".join(parts)


def build_index(papers: List[dict], bench_by_paper: Dict[str, dict]) -> str:
    by_field: Dict[str, List[dict]] = {}
    for p in papers:
        by_field.setdefault(p["field"], []).append(p)

    n_bench = sum(1 for p in papers if bench_by_paper.get(p["rel"], {}).get("status") == "ok")
    cards_html = []
    for field in sorted(by_field):
        title = FIELD_TITLES.get(field, field)
        cards = []
        for p in sorted(by_field[field], key=lambda x: (x["year"] or 0, x["slug"])):
            status_cls = "ok" if p["status"] == "complete" else "planned"
            reason = FIELD_TITLES.get(p["field"], p["field"])
            search = f'{p["title"]} {p["slug"]} {field} {" ".join(p["keywords"])} {p["year"]}'.lower()
            bench = bench_by_paper.get(p["rel"], {})
            bench_txt = ""
            if bench.get("status") == "ok":
                bench_txt = f' · {bench["params"]/1e6:.1f}M params · {bench["latency_mean_ms"]:.1f}ms'
            cards.append(
                f'<a class="card" href="{p["field"]}/{p["slug"]}.html" data-search="{esc(search)}">'
                f'<div class="meta"><span>{esc(p["year"])} · {esc(p["framework"])}</span>'
                f'<span class="badge {status_cls}">{esc(p["status"])}</span></div>'
                f'<h3>{esc(p["title"])}</h3>'
                f'<p>{esc(p["shift"])}{esc(bench_txt)}</p></a>'
            )
        cards_html.append(
            f'<section class="field-section"><h2>{esc(title)} <span class="badge">{len(by_field[field])}</span></h2>'
            f'<div class="grid">{"".join(cards)}</div></section>'
        )

    body = f"""
<div class="hero">
  <h1>Paper to Code</h1>
  <p>Annotated, runnable implementations of classic and modern machine-learning papers.
     Each page pairs the key equations with an explanation of the code, labml.ai style.</p>
  <div class="hero3d-wrap">
    <canvas id="hero3d" class="hero3d-canvas" aria-label="Interactive 3D neural network"></canvas>
    <img class="hero3d-fallback" src="assets/art/hero.svg" alt="Isometric 3D neural network artwork">
    <span class="hero3d-tag">interactive 3D</span>
  </div>
  <div class="stats">
    <div class="stat"><b>{len(papers)}</b><span>papers</span></div>
    <div class="stat"><b>{len(by_field)}</b><span>fields</span></div>
    <div class="stat"><b>{n_bench}</b><span>benchmarked</span></div>
    <div class="stat"><b>CPU</b><span>smoke configs</span></div>
  </div>
  <div class="hero-cta">
    <a href="roadmap.html">🗺️ Next Steps Roadmap</a>
    <a href="exercises.html">🧪 Agentic Lab — 8 exercises</a>
    <a href="benchmarks.html">📊 Benchmarks &amp; 3D art</a>
  </div>
  <input id="paper-search" class="search-box" placeholder="Search papers, keywords, years…">
</div>
{"".join(cards_html)}
"""
    sidebar = build_sidebar(papers, prefix="")
    extra = ('<script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>'
             '<script src="assets/hero3d.js"></script>')
    return page_shell("Home", body, sidebar, root_prefix="", extra_scripts=extra)


def build_paper_page(p: dict, papers: List[dict], bench: Optional[dict]) -> str:
    prefix = "../"
    body_parts = []

    authors = p["authors"]
    author_str = ", ".join(authors[:6]) + (" et al." if len(authors) > 6 else "")
    arxiv_link = ""
    if p["arxiv"]:
        arxiv_link = f' · <a href="https://arxiv.org/abs/{esc(p["arxiv"])}" target="_blank">arXiv:{esc(p["arxiv"])}</a>'

    status_cls = "ok" if p["status"] == "complete" else "planned"
    chips = "".join(f'<span class="chip">{esc(k)}</span>' for k in p["keywords"])
    body_parts.append(f"""
<div class="topnav"><a href="../index.html">Home</a> / {esc(FIELD_TITLES.get(p['field'], p['field']))} / {esc(p['slug'])}</div>
<header class="paper-header">
  <h1>{esc(p['title'])}</h1>
  <div class="authors">{esc(author_str) if author_str else '—'}</div>
  <div class="paper-meta">
    <b>{esc(p['year'])}</b> · {esc(p['venue'])}{arxiv_link}
    · <span class="badge {status_cls}">{esc(p['status'])}</span>
    · framework: {esc(p['framework'])}
  </div>
  <div class="chips">{chips}</div>
</header>
""")

    if p["shift"]:
        body_parts.append(f"""
<section class="section">
  <h2>Why it matters</h2>
  <div class="shift">{esc(p['shift'])}</div>
</section>
""")

    eqs = EQUATIONS.get(p["rel"], [])
    if eqs:
        eq_html = "".join(
            f'<div class="eq"><div class="eq-title">{esc(title)}</div>'
            f'<div class="math">$${latex}$$</div></div>'
            for title, latex in eqs
        )
        body_parts.append(f'<section class="section"><h2>Key equations</h2>{eq_html}</section>')

    # Annotated source
    src_path = pick_primary_source(p["dir"])
    if src_path and src_path.exists():
        blocks = annotate_source(src_path)
        rows = []
        for b in blocks:
            code_html = ""
            if b["code"]:
                numbered = "\n".join(
                    f'<span class="ln">{b["start"] + i}</span>{html.escape(ln)}'
                    for i, ln in enumerate(b["code"].splitlines())
                )
                code_html = f'<div class="annot-code">{numbered}</div>'
            expl = []
            if b["doc"]:
                # preserve paragraphs + paper section references
                doc_html = md_to_html(b["doc"])
                expl.append(doc_html)
            if b["comments"]:
                items = "".join(f"<li>{esc(c)}</li>" for c in b["comments"][:10])
                expl.append(f'<ul class="comment-list">{items}</ul>')
            if not expl:
                expl.append("<p>Implementation block.</p>")
            rows.append(
                f'<div class="annot-row">'
                f'{code_html}'
                f'<div class="annot-expl"><h3>{esc(b["name"])}'
                f'<span class="annot-kind">{esc(b["kind"])}</span></h3>{"".join(expl)}</div>'
                f'</div>'
            )
        body_parts.append(
            f'<section class="section"><h2>Annotated implementation</h2>'
            f'<p style="color:var(--muted);font-size:13px">Source: <code>{esc(str(src_path.relative_to(ROOT)))}</code> — '
            f'each block is shown with its numbered source and explanation.</p>'
            f'<div class="annotated">{"".join(rows)}</div></section>'
        )

    # Benchmark row
    if bench and bench.get("status") == "ok":
        body_parts.append(f"""
<section class="section">
  <h2>Benchmark (smoke config, {esc(bench.get('device','cpu'))})</h2>
  <div class="bench-wrap"><table class="bench-table">
    <tr><th>Parameters</th><th>Trainable</th><th>Latency mean</th><th>Latency median</th><th>Throughput</th><th>Input</th></tr>
    <tr>
      <td>{bench['params']:,}</td>
      <td>{bench['trainable_params']:,}</td>
      <td>{bench['latency_mean_ms']:.2f} ms</td>
      <td>{bench['latency_median_ms']:.2f} ms</td>
      <td>{bench['throughput_samples_per_sec']:.0f} samples/s</td>
      <td>{esc(bench.get('input',''))}</td>
    </tr>
  </table></div>
</section>
""")

    # README
    readme_path = p["dir"] / "README.md"
    if readme_path.exists():
        readme_html = md_to_html(readme_path.read_text(encoding="utf-8", errors="replace"))
        body_parts.append(f'<section class="section"><h2>README</h2><div class="readme">{readme_html}</div></section>')

    body_parts.append(
        f'<section class="section"><h2>Resources</h2><div class="shift">'
        f'Source folder: <code>{esc(p["rel"])}</code></div></section>'
    )

    sidebar = build_sidebar(papers, prefix=prefix, active_rel=p["rel"])
    return page_shell(p["title"], "\n".join(body_parts), sidebar, root_prefix=prefix)


def build_benchmarks_page(papers: List[dict], summary: dict) -> str:
    results = summary.get("results", [])
    ok = [r for r in results if r.get("status") == "ok"]
    ok.sort(key=lambda r: -r.get("params", 0))
    max_lat = max((r.get("latency_mean_ms", 0) for r in ok), default=1.0) or 1.0

    rows = []
    for r in ok:
        bar_w = max(2, int(120 * r["latency_mean_ms"] / max_lat))
        rows.append(
            f'<tr><td><a href="{r["paper"]}.html">{esc(r["title"] or r["paper"])}</a><br>'
            f'<span style="color:var(--muted);font-size:11px">{esc(r["paper"])}</span></td>'
            f'<td>{r["params"]/1e6:.2f}M</td>'
            f'<td>{r["latency_mean_ms"]:.2f} ms</td>'
            f'<td><div class="bar" style="width:{bar_w}px"></div></td>'
            f'<td>{r["throughput_samples_per_sec"]:.0f}</td>'
            f'<td>{r["peak_rss_mb"]:.0f} MB</td>'
            f'<td>{esc(r.get("input",""))}</td></tr>'
        )

    skipped = [r for r in results if r.get("status") != "ok"]
    skip_rows = "".join(
        f'<tr><td>{esc(r["paper"])}</td><td>{esc(r["status"])}</td><td>{esc((r.get("error") or "")[:120])}</td></tr>'
        for r in skipped
    )

    body = f"""
<div class="hero">
  <h1>Benchmarks</h1>
  <p>Unified CPU benchmarks ({esc(summary.get('generated',''))}, torch {esc(summary.get('torch_version',''))}).
     Latency is the mean forward-pass time over {summary.get('runs', 'N')} runs in smoke config.</p>
</div>
<section class="section">
  <h2>3D benchmark visualisation</h2>
  <div class="art-grid">
    <figure><img src="assets/art/benchmarks_3d.png" alt="3D benchmark scatter"><figcaption>3D model cloud: log params × log latency × log throughput.</figcaption></figure>
    <figure><img src="assets/art/benchmarks_3d_bars.png" alt="3D latency bars"><figcaption>3D bars: mean smoke latency by field.</figcaption></figure>
  </div>
</section>
<section class="section">
  <h2>Measured models</h2>
  <div class="bench-wrap"><table class="bench-table">
    <tr><th>Paper</th><th>Params</th><th>Latency</th><th>Rel. latency</th><th>Throughput (samp/s)</th><th>Peak RSS</th><th>Input</th></tr>
    {"".join(rows)}
  </table></div>
</section>
<section class="section">
  <h2>Skipped / errors</h2>
  <div class="bench-wrap"><table class="bench-table">
    <tr><th>Paper</th><th>Status</th><th>Reason</th></tr>
    {skip_rows}
  </table></div>
</section>
"""
    sidebar = build_sidebar(papers, prefix="")
    return page_shell("Benchmarks", body, sidebar, root_prefix="")


def load_benchmarks() -> dict:
    if BENCH_JSON.exists():
        try:
            return json.loads(BENCH_JSON.read_text())
        except Exception:
            return {}
    return {}


EXERCISES_JS = r"""
(function(){
  const $ = id => document.getElementById(id);

  // 1) CoT + Self-Consistency
  window.cotSample = function(){
    const out = $('cot-out'); if(!out) return;
    const votes = {}; let html = '';
    for (let seed = 0; seed < 5; seed++){
      const ans = (seed % 4 === 3) ? '8' : '7';
      votes[ans] = (votes[ans] || 0) + 1;
      html += '<div class="lab-line"><span class="tag">seed ' + seed + '</span>3 + 4 = ' + ans + ' <span class="muted">→ Answer: ' + ans + '</span></div>';
    }
    const winner = Object.entries(votes).sort((a,b)=> b[1]-a[1] || a[0].localeCompare(b[0]))[0];
    html += '<div class="lab-result">Majority vote: <b>' + winner[0] + '</b> · counts: ' + JSON.stringify(votes) + '</div>';
    out.innerHTML = html;
  };

  // 2) ReAct
  const reactSteps = [
    {thought:'First compute 3 + 4.', action:'calculator[3 + 4]', obs:'7'},
    {thought:'Now multiply the result by 5.', action:'calculator[7 * 5]', obs:'35'},
    {thought:'All steps done.', action:null, obs:null, final:'35'}
  ];
  let reactI = 0;
  window.reactStep = function(){
    const out = $('react-out'); if(!out) return;
    if (reactI >= reactSteps.length){
      out.innerHTML += '<div class="lab-result">Complete — Final Answer: 35</div>'; return;
    }
    const s = reactSteps[reactI++];
    let html = '<div class="lab-line"><span class="tag">step ' + reactI + '</span><b>Thought:</b> ' + s.thought + '</div>';
    if (s.action) {
      html += '<div class="lab-line"><b>Action:</b> <code>' + s.action + '</code></div>';
      html += '<div class="lab-line"><b>Observation:</b> ' + s.obs + '</div>';
    } else {
      html += '<div class="lab-result">Final Answer: <b>' + s.final + '</b></div>';
    }
    out.innerHTML += html;
  };
  window.reactReset = function(){
    reactI = 0;
    const out = $('react-out');
    if (out) out.innerHTML = '<div class="muted">Click Run step — question: What is 3 + 4 multiplied by 5?</div>';
  };

  // 3) Tree-of-Thoughts beam search on a 5x5 grid
  window.runTot = function(width){
    const out = $('tot-out'); const grid = $('tot-grid');
    if (!out || !grid) return;
    const start = [0,0], goal = [2,2], size = 5;
    const manhattan = s => Math.abs(s[0]-goal[0]) + Math.abs(s[1]-goal[1]);
    const neighbors = s => [[s[0]+1,s[1]],[s[0],s[1]+1],[s[0]-1,s[1]],[s[0],s[1]-1]].filter(([x,y]) => x>=0 && x<size && y>=0 && y<size);
    let beam = [[start]]; let expanded = 0; let found = null; let finalBeam = beam;
    for (let d = 0; d < 5 && !found; d++){
      let cands = []; const seen = new Set();
      for (const path of beam){
        const last = path[path.length-1];
        for (const nxt of neighbors(last)){
          expanded++;
          const key = nxt.join(',');
          if (seen.has(key)) continue;
          seen.add(key);
          const np = path.concat([nxt]);
          if (nxt[0] === goal[0] && nxt[1] === goal[1]){ found = np; break; }
          cands.push([manhattan(nxt), np]);
        }
        if (found) break;
      }
      if (found) break;
      cands.sort((a,b) => a[0]-b[0] || String(a[1]).localeCompare(String(b[1])));
      beam = cands.slice(0, width).map(t => t[1]);
      finalBeam = beam;
    }
    const path = found || (finalBeam[0] || [start]);
    const onPath = new Set(path.map(p => p.join(',')));
    const cells = [];
    for (let y = 0; y < size; y++){
      for (let x = 0; x < size; x++){
        const key = x + ',' + y;
        let cls = 'tot-cell';
        if (key === '0,0') cls += ' start';
        if (key === '2,2') cls += ' goal';
        if (onPath.has(key)) cls += ' path';
        cells.push('<div class="' + cls + '">' + key + '</div>');
      }
    }
    grid.innerHTML = cells.join('');
    out.innerHTML = '<div class="lab-result">beam width ' + width + ' · success=' + (found ? 'true' : 'false') +
      ' · nodes expanded=' + expanded + ' · path length=' + (path.length - 1) + '</div>';
  };

  // 4) Reflexion
  const reflGuesses = [
    {guess:1, fb:'too low (guess higher)', refl:'The guess 1 was too low. I should try higher.'},
    {guess:3, fb:'too low (guess higher)', refl:'The guess 3 was too low. I should try higher.'},
    {guess:4, fb:'correct', refl:'Guess 4 was correct.'}
  ];
  let reflI = 0;
  window.reflStep = function(){
    const out = $('refl-out'); if(!out) return;
    if (reflI >= reflGuesses.length){
      out.innerHTML += '<div class="lab-result">Complete — success in ' + reflI + ' trials</div>'; return;
    }
    const g = reflGuesses[reflI++];
    out.innerHTML += '<div class="lab-line"><span class="tag">trial ' + reflI + '</span>guess <b>' + g.guess + '</b> → <i>' + g.fb + '</i>' +
      (g.fb === 'correct' ? '' : '<br><span class="muted">reflection: ' + g.refl + '</span>') + '</div>';
  };
  window.reflReset = function(){
    reflI = 0;
    const out = $('refl-out');
    if (out) out.innerHTML = '<div class="muted">Secret is 4 (range 1..5). Click Run trial.</div>';
  };

  // 5) GRPO advantages
  window.calcGrpo = function(){
    const raw = (($('grpo-rewards') && $('grpo-rewards').value) || '').split(',').map(x => parseFloat(x.trim())).filter(x => !isNaN(x));
    const out = $('grpo-out'); if(!out) return;
    if (raw.length < 2){ out.innerHTML = '<div class="lab-result">Enter at least 2 rewards.</div>'; return; }
    const mean = raw.reduce((a,b) => a+b, 0) / raw.length;
    const variance = raw.reduce((a,b) => a + (b-mean)*(b-mean), 0) / (raw.length - 1);
    const std = Math.sqrt(variance) || 1e-8;
    const adv = raw.map(r => ((r - mean) / std).toFixed(3));
    out.innerHTML = '<div class="lab-result">mean=' + mean.toFixed(3) + ' · std=' + std.toFixed(3) +
      '<br>advantages: <b>[' + adv.join(', ') + ']</b></div>';
  };

  // 6) DPO loss
  window.calcDpo = function(){
    const lc = +$('dpo-lc').value, lr = +$('dpo-lr').value, rc = +$('dpo-rc').value, rr = +$('dpo-rr').value, beta = +$('dpo-beta').value;
    const margin = beta * ((lc - rc) - (lr - rr));
    const loss = -Math.log(1 / (1 + Math.exp(-margin)));
    $('dpo-out').innerHTML = '<div class="lab-result">reward margin = <b>' + margin.toFixed(4) +
      '</b> · DPO loss = <b>' + loss.toFixed(4) + '</b></div>';
  };

  // 7) RAG retriever
  const ragDocs = [
    'The capital of France is Paris.',
    'The capital of Japan is Tokyo.',
    'Water boils at 100 degrees Celsius.',
    'The speed of light is 299792458 m/s.',
    'The largest planet is Jupiter.'
  ];
  function tokenize(s){ return s.toLowerCase().match(/[a-z0-9]+/g) || []; }
  window.calcRag = function(){
    const q = tokenize($('rag-q').value);
    const out = $('rag-out'); if(!out) return;
    if (!q.length){ out.innerHTML = '<div class="lab-result">Enter a question.</div>'; return; }
    const N = ragDocs.length;
    const docs = ragDocs.map(tokenize);
    const df = {};
    docs.forEach(toks => new Set(toks).forEach(t => df[t] = (df[t] || 0) + 1));
    const idf = t => Math.log((1 + N) / (1 + (df[t] || 0))) + 1;
    function vec(toks){
      const tf = {}; toks.forEach(t => tf[t] = (tf[t] || 0) + 1);
      const v = {};
      for (const [t, c] of Object.entries(tf)) if (t in df) v[t] = c * idf(t);
      const norm = Math.sqrt(Object.values(v).reduce((a,b) => a + b*b, 0)) || 1;
      for (const t in v) v[t] /= norm;
      return v;
    }
    const qv = vec(q);
    const qset = new Set(q);
    const scores = docs.map((toks, i) => {
      const dv = vec(toks);
      let s = 0; for (const t in qv) s += qv[t] * (dv[t] || 0);
      return [i, s, [...new Set(toks)].filter(t => qset.has(t)).length];
    });
    scores.sort((a,b) => b[1]-a[1] || b[2]-a[2]);
    const top = scores.slice(0, 2);
    const best = ragDocs[top[0][0]];
    const m = best.match(/(?:is|are|was|at)\s+([^.]+)/);
    const ans = m ? m[1].trim() : best;
    out.innerHTML = '<div class="lab-result">top docs: ' + top.map(t => '#' + t[0] + ' (' + t[1].toFixed(3) + ')').join(' · ') +
      '<br>answer from top doc: <b>' + ans + '</b></div>';
  };

  document.addEventListener('DOMContentLoaded', function(){
    if ($('cot-out')) cotSample();
    reactReset(); reflReset();
    if ($('tot-grid')) runTot(2);
    if ($('grpo-out')) calcGrpo();
    if ($('dpo-out')) calcDpo();
    if ($('rag-out')) { $('rag-q').value = 'What is the capital of France?'; calcRag(); }
  });
})();
"""


EXERCISES_META = [
    {"dir": "01_cot_self_consistency", "title": "Chain-of-Thought + Self-Consistency",
     "papers": "Wei et al. 2022 · Wang et al. 2022", "arxiv": "2201.11903 / 2203.11171",
     "skill": "Elicit reasoning, extract answers, majority vote"},
    {"dir": "02_react", "title": "ReAct",
     "papers": "Yao et al. 2022", "arxiv": "2210.03629",
     "skill": "Thought → Action → Observation loop with tools"},
    {"dir": "03_tree_of_thoughts", "title": "Tree-of-Thoughts",
     "papers": "Yao et al. 2023", "arxiv": "2305.10601",
     "skill": "Beam search over thought states with scoring"},
    {"dir": "04_reflexion", "title": "Reflexion",
     "papers": "Shinn et al. 2023", "arxiv": "2303.11366",
     "skill": "Verbal self-reflection across trials"},
    {"dir": "05_toolformer", "title": "Toolformer",
     "papers": "Schick et al. 2023", "arxiv": "2302.04761",
     "skill": "Self-supervised annotation of useful API calls"},
    {"dir": "06_rag", "title": "RAG",
     "papers": "Lewis et al. 2020", "arxiv": "2005.11401",
     "skill": "TF-IDF retrieval + extractive reader"},
    {"dir": "07_dpo", "title": "DPO",
     "papers": "Rafailov et al. 2023", "arxiv": "2305.18290",
     "skill": "Closed-form preference optimisation loss"},
    {"dir": "08_grpo", "title": "GRPO",
     "papers": "DeepSeekMath 2024", "arxiv": "2402.03300",
     "skill": "Group-relative advantages + clipped objective"},
]


def build_roadmap_page(papers: List[dict]) -> str:
    docs = ["README.md", "01_evaluation_plan.md", "02_agentic_llm_plan.md",
            "03_vision_multimodal_plan.md", "04_engineering_plan.md",
            "05_exercises_agentic.md"]
    toc, sections = [], []
    for i, name in enumerate(docs):
        path = NEXT_STEPS_DIR / name
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        title = next((ln[2:].strip() for ln in lines if ln.startswith("# ")), name)
        body = "\n".join(ln for ln in lines if not ln.startswith("# ")).strip()
        anchor = f"doc-{i}"
        toc.append(f'<a href="#{anchor}">{esc(title)}</a>')
        sections.append(f'<section class="section" id="{anchor}"><h2>{esc(title)}</h2>'
                        f'<div class="readme">{md_to_html(body)}</div></section>')

    body = f"""
<div class="hero">
  <h1>Next Steps Roadmap</h1>
  <p>Evaluation harness, agentic LLM track, vision/multimodal expansion and
     engineering upgrades planned in the <code>next_steps/</code> folder.</p>
  <img src="assets/art/hero.svg" alt="Paper to Code artwork" style="width:100%;border-radius:14px;border:1px solid var(--border);margin-top:12px">
</div>
<section class="section">
  <h2>On this page</h2>
  <div class="hero-cta">{''.join(toc)}</div>
</section>
{''.join(sections)}
"""
    sidebar = build_sidebar(papers, prefix="")
    return page_shell("Roadmap", body, sidebar, root_prefix="")


def build_exercises_page(papers: List[dict]) -> str:
    cards = []
    for i, ex in enumerate(EXERCISES_META, 1):
        card = (
            f'<a class="ex-card" href="exercises/{ex["dir"]}.html">'
            f'<div class="ex-meta">Exercise {i:02d} · arXiv:{esc(ex["arxiv"])}</div>'
            f'<h3>{esc(ex["title"])}</h3>'
            f'<div class="ex-meta">{esc(ex["papers"])}</div>'
            f'<p>{esc(ex["skill"])}</p>'
            f'<span class="ex-step">starter + solution + tests</span>'
            f'</a>'
        )
        cards.append(card)

    body = f"""
<div class="hero">
  <h1>Agentic Lab</h1>
  <p>Practice the algorithms behind agentic and aligned LLMs: 8 runnable
     exercises (stub → solution → tests) using deterministic mock tools.
     Source lives in <code>next_steps/exercises/agentic/</code>.</p>
  <img src="assets/art/agentic_lab.svg" alt="Agentic lab loop" style="width:100%;border-radius:14px;border:1px solid var(--border);margin:12px 0">
  <div class="hero-cta">
    <a href="roadmap.html">🗺️ Roadmap</a>
    <a href="benchmarks.html">📊 Benchmarks</a>
  </div>
</div>

<section class="section">
  <h2>Learning path — 8 exercises</h2>
  <div class="ex-grid">{''.join(cards)}</div>
</section>

<section class="section">
  <h2>How to use an exercise</h2>
  <div class="readme">
    <p>Each folder has <code>README.md</code>, <code>exercise.py</code> (your TODO
       starter), <code>solution.py</code> (reference) and <code>test_exercise.py</code>.</p>
    <pre class="md-code"><code>cd next_steps/exercises/agentic/02_react
pytest test_exercise.py -v                           # reference solution
EXERCISE_IMPL=exercise pytest test_exercise.py -v    # your implementation
python next_steps/exercises/agentic/run_all.py       # all 8 solutions
python next_steps/exercises/agentic/run_all.py --check-student</code></pre>
    <p>Evaluate the reference solutions with
       <code>python next_steps/evaluation/eval_harness.py</code>.</p>
  </div>
</section>

<section class="section">
  <h2>Interactive labs (run in your browser)</h2>
  <div class="lab-grid">
    <div class="lab-card">
      <h3>01 · CoT + Self-Consistency</h3>
      <p class="lab-desc">Sample 5 reasoning traces with one noisy seed and take the majority vote.</p>
      <button class="lab-btn" onclick="cotSample()">Sample 5</button>
      <div class="lab-out" id="cot-out"></div>
    </div>
    <div class="lab-card">
      <h3>02 · ReAct loop</h3>
      <p class="lab-desc">Step through Thought → Action → Observation for
         <em>What is 3 + 4 multiplied by 5?</em></p>
      <button class="lab-btn" onclick="reactStep()">Run step</button>
      <button class="lab-btn ghost" onclick="reactReset()">Reset</button>
      <div class="lab-out" id="react-out"></div>
    </div>
    <div class="lab-card">
      <h3>03 · Tree-of-Thoughts beam search</h3>
      <p class="lab-desc">5×5 grid from (0,0) to (2,2); compare beam widths.</p>
      <button class="lab-btn" onclick="runTot(1)">beam 1</button>
      <button class="lab-btn" onclick="runTot(2)">beam 2</button>
      <button class="lab-btn" onclick="runTot(4)">beam 4</button>
      <div class="tot-grid" id="tot-grid"></div>
      <div class="lab-out" id="tot-out"></div>
    </div>
    <div class="lab-card">
      <h3>04 · Reflexion</h3>
      <p class="lab-desc">Guess the secret number with verbal reflection memory.</p>
      <button class="lab-btn" onclick="reflStep()">Run trial</button>
      <button class="lab-btn ghost" onclick="reflReset()">Reset</button>
      <div class="lab-out" id="refl-out"></div>
    </div>
    <div class="lab-card">
      <h3>05 · GRPO group advantages</h3>
      <p class="lab-desc">Enter rewards of a group (comma separated); see A<sub>i</sub> = (r<sub>i</sub>−μ)/σ.</p>
      <div class="lab-row"><label>rewards <input id="grpo-rewards" value="1,0,0,1" style="width:140px"></label></div>
      <button class="lab-btn" onclick="calcGrpo()">Compute</button>
      <div class="lab-out" id="grpo-out"></div>
    </div>
    <div class="lab-card">
      <h3>06 · DPO loss</h3>
      <p class="lab-desc">Closed-form preference loss and reward margin.</p>
      <div class="lab-row">
        <label>logp chosen <input id="dpo-lc" value="-0.5"></label>
        <label>logp rejected <input id="dpo-lr" value="-1.0"></label>
      </div>
      <div class="lab-row">
        <label>ref chosen <input id="dpo-rc" value="-0.8"></label>
        <label>ref rejected <input id="dpo-rr" value="-0.6"></label>
        <label>beta <input id="dpo-beta" value="0.1"></label>
      </div>
      <button class="lab-btn" onclick="calcDpo()">Compute</button>
      <div class="lab-out" id="dpo-out"></div>
    </div>
    <div class="lab-card">
      <h3>07 · RAG mini retriever</h3>
      <p class="lab-desc">TF-IDF cosine retrieval over 5 documents + extractive answer.</p>
      <div class="lab-row"><label>question <input id="rag-q" style="width:260px" value="What is the capital of France?"></label></div>
      <button class="lab-btn" onclick="calcRag()">Retrieve</button>
      <div class="lab-out" id="rag-out"></div>
    </div>
  </div>
</section>
"""
    sidebar = build_sidebar(papers, prefix="")
    extra = '<script src="assets/exercises.js"></script>'
    return page_shell("Agentic Lab", body, sidebar, root_prefix="", extra_scripts=extra)


def build_exercise_detail_page(ex: dict, papers: List[dict]) -> str:
    folder = EXERCISES_DIR / ex["dir"]
    readme_path = folder / "README.md"
    solution_path = folder / "solution.py"
    parts = [f'<div class="topnav"><a href="../exercises.html">Agentic Lab</a> / {esc(ex["dir"])}</div>']
    parts.append(f'''
<header class="paper-header">
  <h1>{esc(ex["title"])}</h1>
  <div class="paper-meta">{esc(ex["papers"])} · <a href="https://arxiv.org/abs/{esc(ex["arxiv"].split("/")[0].strip())}" target="_blank">arXiv:{esc(ex["arxiv"])}</a></div>
  <div class="chips"><span class="chip">agentic</span><span class="chip">exercise</span><span class="chip">toy task</span></div>
</header>
''')
    if readme_path.exists():
        parts.append('<section class="section"><h2>Exercise instructions</h2>'
                     f'<div class="readme">{md_to_html(readme_path.read_text())}</div></section>')
    if solution_path.exists():
        blocks = annotate_source(solution_path)
        rows = []
        for b in blocks:
            code_html = ""
            if b["code"]:
                numbered = "\n".join(
                    f'<span class="ln">{b["start"] + i}</span>{html.escape(ln)}'
                    for i, ln in enumerate(b["code"].splitlines())
                )
                code_html = f'<div class="annot-code">{numbered}</div>'
            expl = md_to_html(b["doc"]) if b["doc"] else "<p>Implementation block.</p>"
            rows.append(f'<div class="annot-row">{code_html}<div class="annot-expl">'
                        f'<h3>{esc(b["name"])}<span class="annot-kind">{esc(b["kind"])}</span></h3>{expl}</div></div>')
        parts.append(f'<section class="section"><h2>Reference solution</h2>'
                     f'<div class="annotated">{"".join(rows)}</div></section>')
    parts.append(f'<section class="section"><h2>Files</h2><div class="shift">'
                 f'<code>next_steps/exercises/agentic/{esc(ex["dir"])}/</code> — '
                 f'README.md · exercise.py · solution.py · test_exercise.py</div></section>')
    sidebar = build_sidebar(papers, prefix="../")
    return page_shell(ex["title"], "\n".join(parts), sidebar, root_prefix="../")




def build_evaluation_page(papers: List[dict]) -> str:
    data = {}
    if EVAL_JSON.exists():
        try:
            data = json.loads(EVAL_JSON.read_text())
        except Exception:
            data = {}
    summary = data.get("summary", {})
    agentic = data.get("agentic", [])
    inventory = data.get("inventory", [])

    stats_html = ""
    if summary:
        stats_html = (
            '<div class="stats">'
            f'<div class="stat"><b>{summary.get("papers", 0)}</b><span>papers</span></div>'
            f'<div class="stat"><b>{summary.get("complete", 0)}</b><span>complete</span></div>'
            f'<div class="stat"><b>{summary.get("with_tests", 0)}</b><span>with tests</span></div>'
            f'<div class="stat"><b>{summary.get("with_readme", 0)}</b><span>with README</span></div>'
            f'<div class="stat"><b>{summary.get("benchmarked", 0)}</b><span>benchmarked</span></div>'
            '</div>'
        )

    agentic_rows = "".join(
        f'<tr><td>{esc(r.get("paper",""))}</td><td>{esc(r.get("task",""))}</td>'
        f'<td>{esc(r.get("metric",""))}</td><td><b>{esc(str(r.get("value","")))}</b></td>'
        f'<td>{esc(r.get("details",""))}</td></tr>'
        for r in agentic
    )
    agentic_section = ""
    if agentic_rows:
        agentic_section = f"""
<section class="section">
  <h2>Agentic &amp; reasoning task metrics</h2>
  <div class="bench-wrap"><table class="bench-table">
    <tr><th>Paper</th><th>Task</th><th>Metric</th><th>Value</th><th>Details</th></tr>
    {agentic_rows}
  </table></div>
</section>"""

    inv_rows = []
    for r in inventory:
        inv_rows.append(
            f'<tr><td>{esc(r.get("paper",""))}</td><td><span class="badge ok">{esc(r.get("status",""))}</span></td>'
            f'<td>{r.get("tests", 0)}</td><td>{"yes" if r.get("has_readme") else "no"}</td>'
            f'<td>{esc(r.get("benchmark_status",""))}</td></tr>'
        )
    inv_section = f"""
<section class="section">
  <h2>Paper inventory ({len(inventory)})</h2>
  <div class="bench-wrap"><table class="bench-table">
    <tr><th>Paper</th><th>Status</th><th>Tests</th><th>README</th><th>Benchmark</th></tr>
    {''.join(inv_rows)}
  </table></div>
</section>"""

    body = f"""
<div class="hero">
  <h1>Evaluation</h1>
  <p>Unified evaluation report generated by <code>scripts/evaluate_all.py</code>:
     agentic task metrics plus a repository paper inventory (status, test counts,
     README, benchmark coverage).</p>
  {stats_html}
  <div class="hero-cta">
    <a href="benchmarks.html">📊 Benchmarks</a>
    <a href="exercises.html">🧪 Agentic Lab</a>
    <a href="roadmap.html">🗺️ Roadmap</a>
  </div>
</div>
{agentic_section}
{inv_section}
"""
    if not data:
        body = body.replace("<h1>Evaluation</h1>",
                            "<h1>Evaluation</h1><p>Run <code>python scripts/evaluate_all.py</code> to generate this report.</p>")
    sidebar = build_sidebar(papers, prefix="")
    return page_shell("Evaluation", body, sidebar, root_prefix="")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "site"))
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "assets").mkdir(parents=True)

    papers = discover_papers()
    summary = load_benchmarks()
    bench_by_paper = {r["paper"]: r for r in summary.get("results", [])}

    (out / "assets" / "style.css").write_text(CSS)
    (out / "assets" / "app.js").write_text(APP_JS)
    (out / "assets" / "hero3d.js").write_text(HERO3D_JS)
    (out / "assets" / "exercises.js").write_text(EXERCISES_JS)
    # copy art assets
    import shutil as _shutil
    art_src = ROOT / "docs" / "art"
    if art_src.exists():
        art_dst = out / "assets" / "art"
        art_dst.mkdir(parents=True, exist_ok=True)
        for f in art_src.iterdir():
            if f.is_file():
                _shutil.copy2(f, art_dst / f.name)
    (out / "index.html").write_text(build_index(papers, bench_by_paper))
    (out / "benchmarks.html").write_text(build_benchmarks_page(papers, summary))
    (out / "roadmap.html").write_text(build_roadmap_page(papers))
    (out / "exercises.html").write_text(build_exercises_page(papers))
    (out / "evaluation.html").write_text(build_evaluation_page(papers))
    (out / "exercises").mkdir(parents=True, exist_ok=True)
    for ex in EXERCISES_META:
        (out / "exercises" / f'{ex["dir"]}.html').write_text(
            build_exercise_detail_page(ex, papers))

    for p in papers:
        page_dir = out / p["field"]
        page_dir.mkdir(parents=True, exist_ok=True)
        page = build_paper_page(p, papers, bench_by_paper.get(p["rel"]))
        (page_dir / f'{p["slug"]}.html').write_text(page)

    print(f"Built site with {len(papers)} paper pages, roadmap, agentic lab ({len(EXERCISES_META)} exercises) -> {out}")
    print(f"Open: {out / 'index.html'}")


if __name__ == "__main__":
    main()