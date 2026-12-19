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
@media(max-width:960px){
  .sidebar{display:none}
  .main{padding:18px 16px 60px}
  .annot-row{grid-template-columns:1fr}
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

    for p in papers:
        page_dir = out / p["field"]
        page_dir.mkdir(parents=True, exist_ok=True)
        page = build_paper_page(p, papers, bench_by_paper.get(p["rel"]))
        (page_dir / f'{p["slug"]}.html').write_text(page)

    print(f"Built site with {len(papers)} paper pages -> {out}")
    print(f"Open: {out / 'index.html'}")


if __name__ == "__main__":
    main()