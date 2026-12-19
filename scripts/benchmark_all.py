#!/usr/bin/env python3
"""
Unified benchmark runner for all paper implementations.

Discovers every paper folder with paper.yaml and benchmarks its model
(parameters, forward latency, throughput, peak memory) on CPU (or CUDA).

Usage:
    python scripts/benchmark_all.py                 # benchmark all torch models
    python scripts/benchmark_all.py --field 03_cnn
    python scripts/benchmark_all.py --paper 12_efficient_compression/lora
    python scripts/benchmark_all.py --runs 20 --write-md docs/BENCHMARKS.md
"""
from __future__ import annotations

import argparse
import importlib
import json
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
import yaml

ROOT = Path(__file__).parent.parent
PAPER_DIR = ROOT / "paper_implementations"
RESULTS_DIR = ROOT / "benchmarks" / "results"


# ============================================================
# Discovery
# ============================================================

def discover_papers(field: Optional[str] = None, paper: Optional[str] = None) -> List[Path]:
    """Find all folders containing a paper.yaml."""
    found: List[Path] = []
    if paper:
        candidates = [PAPER_DIR / paper]
    elif field:
        candidates = [PAPER_DIR / field]
    else:
        candidates = [d for d in PAPER_DIR.iterdir() if d.is_dir() and not d.name.startswith("_")]

    for base in candidates:
        if not base.exists():
            continue
        for yml in base.rglob("paper.yaml"):
            if "__pycache__" in str(yml):
                continue
            found.append(yml.parent)
    return sorted(set(found))


def load_meta(paper_dir: Path) -> dict:
    with open(paper_dir / "paper.yaml") as f:
        return yaml.safe_load(f) or {}


# ============================================================
# Model factories for single-file implementations
# ============================================================

def _import_file(path: Path, name: str):
    """Import a python module from a file path with a unique name.

    Adds the file's directory to sys.path so intra-paper imports
    (e.g. ``from config import get_config``) resolve, and evicts the
    shared ``config``/``model`` module names afterwards to prevent
    cross-paper contamination.
    """
    import importlib.util
    import contextlib
    import io

    paper_dir = str(path.parent)
    added = paper_dir not in sys.path
    if added:
        sys.path.insert(0, paper_dir)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot import {path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        with contextlib.redirect_stdout(io.StringIO()):
            spec.loader.exec_module(mod)
        return mod
    finally:
        # Evict shared module names so the next paper's `config`/`model` wins
        for shared in ("config", "model", "data", "utils"):
            if shared in sys.modules and getattr(sys.modules[shared], "__file__", "").startswith(paper_dir):
                del sys.modules[shared]


def _factory_llama(paper_dir: Path):
    mod = _import_file(paper_dir / "llama.py", "bench_llama")
    cfg = mod.LLaMAConfig(dim=128, n_layers=2, n_heads=4, vocab_size=1000, max_seq_len=64)
    model = mod.LLaMA(cfg)
    x = torch.randint(0, 1000, (2, 32))
    return model, lambda m: m(x)[0], "tokens(2,32)"


def _factory_llama2(paper_dir: Path):
    mod = _import_file(paper_dir / "llama2.py", "bench_llama2")
    cfg = mod.LLaMA2Config(dim=128, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=1000, max_seq_len=64)
    model = mod.LLaMA2(cfg)
    x = torch.randint(0, 1000, (2, 32))
    return model, lambda m: m(x)[0], "tokens(2,32)"


def _factory_mistral(paper_dir: Path):
    mod = _import_file(paper_dir / "mistral.py", "bench_mistral")
    cfg = mod.MistralConfig(dim=128, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=1000,
                            hidden_dim=512, max_seq_len=64, sliding_window=32)
    model = mod.Mistral(cfg)
    x = torch.randint(0, 1000, (2, 32))
    return model, lambda m: m(x)[0], "tokens(2,32)"


def _factory_mixtral(paper_dir: Path):
    mod = _import_file(paper_dir / "mixtral.py", "bench_mixtral")
    cfg = mod.MixtralConfig(dim=128, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=1000,
                            hidden_dim=512, max_seq_len=64, num_experts=4,
                            num_experts_per_tok=2, sliding_window=32)
    model = mod.Mixtral(cfg)
    x = torch.randint(0, 1000, (2, 32))
    return model, lambda m: m(x)[0], "tokens(2,32)"


def _factory_mamba(paper_dir: Path):
    mod = _import_file(paper_dir / "mamba.py", "bench_mamba")
    cfg = mod.MambaConfig(d_model=128, n_layers=2, vocab_size=1000, d_state=16, d_conv=4, expand=2)
    model = mod.Mamba(cfg)
    x = torch.randint(0, 1000, (2, 32))
    return model, lambda m: m(x)[0], "tokens(2,32)"


def _factory_flash(paper_dir: Path):
    mod = _import_file(paper_dir / "flash_attention_2.py", "bench_flash")
    model = mod.FlashAttention2(d_model=128, n_heads=4)
    q = torch.randn(2, 32, 128)
    k = torch.randn(2, 32, 128)
    v = torch.randn(2, 32, 128)
    return model, lambda m: m(q, k, v), "q,k,v (2,32,128)"


def _factory_ring(paper_dir: Path):
    mod = _import_file(paper_dir / "ring_attention.py", "bench_ring")
    model = mod.RingAttention(d_model=128, n_heads=4, ring_size=2)
    x = torch.randn(2, 32, 128)
    return model, lambda m: m(x, x, x), "x(2,32,128)"


def _factory_lora(paper_dir: Path):
    mod = _import_file(paper_dir / "lora.py", "bench_lora")
    base = torch.nn.Sequential(
        torch.nn.Linear(128, 256), torch.nn.ReLU(), torch.nn.Linear(256, 128)
    )
    cfg = mod.LoRAConfig(r=4, alpha=8, target_modules=["0", "2"])
    model = mod.LoRAModel(base, cfg)
    x = torch.randn(2, 10, 128)
    return model, lambda m: m(x), "x(2,10,128)"


def _factory_qlora(paper_dir: Path):
    mod = _import_file(paper_dir / "qlora.py", "bench_qlora")
    base = torch.nn.Sequential(
        torch.nn.Linear(128, 256), torch.nn.ReLU(), torch.nn.Linear(256, 128)
    )
    cfg = mod.QLoRAConfig(r=4, alpha=8, target_modules=["0", "2"], block_size=64)
    model = mod.QLoRAModel(base, cfg)
    x = torch.randn(2, 10, 128)
    return model, lambda m: m(x), "x(2,10,128)"


def _factory_mod(paper_dir: Path):
    mod = _import_file(paper_dir / "mixture_of_depths.py", "bench_mod")
    cfg = mod.MoDConfig(dim=128, n_layers=2, n_heads=4, vocab_size=1000, max_seq_len=64)
    model = mod.MoDModel(cfg)
    x = torch.randint(0, 1000, (2, 32))
    return model, lambda m: m(x)[0], "tokens(2,32)"


def _factory_bitnet(paper_dir: Path):
    mod = _import_file(paper_dir / "bitnet.py", "bench_bitnet")
    cfg = mod.BitNetConfig(dim=128, n_layers=2, n_heads=4, vocab_size=1000, max_seq_len=64)
    model = mod.BitNet(cfg)
    x = torch.randint(0, 1000, (2, 32))
    return model, lambda m: m(x)[0], "tokens(2,32)"


def _factory_dora(paper_dir: Path):
    mod = _import_file(paper_dir / "dora.py", "bench_dora")
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear1 = torch.nn.Linear(128, 256)
            self.linear2 = torch.nn.Linear(256, 128)
        def forward(self, x):
            return self.linear2(torch.relu(self.linear1(x)))
    cfg = mod.DoRAConfig(r=4, alpha=8, target_modules=["linear1", "linear2"])
    model = mod.DoRAModel(M(), cfg)
    x = torch.randn(2, 10, 128)
    return model, lambda m: m(x), "x(2,10,128)"



def _factory_bert(paper_dir: Path):
    if str(paper_dir) not in sys.path:
        sys.path.insert(0, str(paper_dir))
    mod = _import_file(paper_dir / "model.py", "bench_bert")
    cfg_mod = _import_file(paper_dir / "config.py", "bench_bert_cfg")
    cfg = cfg_mod.BertConfig(vocab_size=1000, hidden_size=128, num_hidden_layers=2,
                             num_attention_heads=4, intermediate_size=256,
                             max_position_embeddings=64)
    model = mod.BertModel(cfg)
    x = torch.randint(0, 1000, (2, 32))
    return model, lambda m: m(x), "tokens(2,32)"



def _factory_deepseekmath(paper_dir: Path):
    mod = _import_file(paper_dir / "deepseekmath.py", "bench_deepseekmath")
    model = mod.TinyCausalLM(vocab_size=8, d_model=32, n_layers=1, n_heads=2, max_seq_len=8)
    x = torch.randint(0, 8, (2, 6))
    return model, lambda m: m(x), "tokens(2,6)"



def _factory_vae(paper_dir: Path):
    if str(paper_dir) not in sys.path:
        sys.path.insert(0, str(paper_dir))
    cfg_mod = _import_file(paper_dir / "config.py", "bench_vae_cfg")
    mod = _import_file(paper_dir / "model.py", "bench_vae")
    cfg = cfg_mod.get_config("smoke")
    model = mod.build_model(cfg)
    x = torch.rand(cfg.batch_size, 1, 28, 28)
    return model, lambda m: m(x)[0], f"x{tuple(x.shape)}"


def _factory_ddpm(paper_dir: Path):
    if str(paper_dir) not in sys.path:
        sys.path.insert(0, str(paper_dir))
    cfg_mod = _import_file(paper_dir / "config.py", "bench_ddpm_cfg")
    mod = _import_file(paper_dir / "model.py", "bench_ddpm")
    cfg = cfg_mod.get_config("smoke")
    model = mod.build_model(cfg)
    x = torch.rand(cfg.batch_size, 1, 8, 8)
    return model, lambda m: m(x), f"x{tuple(x.shape)}"


def _factory_clip(paper_dir: Path):
    if str(paper_dir) not in sys.path:
        sys.path.insert(0, str(paper_dir))
    cfg_mod = _import_file(paper_dir / "config.py", "bench_clip_cfg")
    mod = _import_file(paper_dir / "model.py", "bench_clip")
    cfg = cfg_mod.get_config("smoke")
    model = mod.build_model(cfg)
    images = torch.randn(cfg.batch_size, 3, 16, 16)
    tokens = torch.randint(0, 64, (cfg.batch_size, 5))
    return model, lambda m: m(images, tokens)[0], f"images,tokens({cfg.batch_size})"


def _factory_gpt_mini(paper_dir: Path):
    if str(paper_dir) not in sys.path:
        sys.path.insert(0, str(paper_dir))
    cfg_mod = _import_file(paper_dir / "config.py", "bench_gptmini_cfg")
    mod = _import_file(paper_dir / "model.py", "bench_gptmini")
    cfg = cfg_mod.get_config("smoke")
    model = mod.build_model(cfg)
    x = torch.randint(0, cfg.model_kwargs.get("vocab_size", 64), (4, 16))
    return model, lambda m: m(x)[0], f"tokens{tuple(x.shape)}"


def _factory_dpo(paper_dir: Path):
    if str(paper_dir) not in sys.path:
        sys.path.insert(0, str(paper_dir))
    cfg_mod = _import_file(paper_dir / "config.py", "bench_dpo_cfg")
    mod = _import_file(paper_dir / "model.py", "bench_dpo")
    cfg = cfg_mod.get_config("smoke")
    model = mod.build_model(cfg)
    x = torch.randint(0, 16, (cfg.batch_size, 6))
    return model, lambda m: m(x), f"tokens{tuple(x.shape)}"


def _factory_seq2seq(paper_dir: Path):
    if str(paper_dir) not in sys.path:
        sys.path.insert(0, str(paper_dir))
    cfg_mod = _import_file(paper_dir / "config.py", "bench_seq2seq_cfg")
    mod = _import_file(paper_dir / "model.py", "bench_seq2seq")
    cfg = cfg_mod.get_config("smoke")
    model = mod.build_model(cfg)
    src = torch.randint(1, 20, (cfg.batch_size, 6))
    tgt = torch.randint(1, 20, (cfg.batch_size, 5))
    return model, lambda m: m(src, tgt)[0], f"src,tgt({cfg.batch_size})"


def _factory_adamw(paper_dir: Path):
    if str(paper_dir) not in sys.path:
        sys.path.insert(0, str(paper_dir))
    cfg_mod = _import_file(paper_dir / "config.py", "bench_adamw_cfg")
    mod = _import_file(paper_dir / "model.py", "bench_adamw")
    cfg = cfg_mod.get_config("smoke")
    model = mod.build_model(cfg)
    x = torch.randn(cfg.batch_size, 32)
    return model, lambda m: m(x), f"x{tuple(x.shape)}"


def _factory_init_schemes(paper_dir: Path):
    if str(paper_dir) not in sys.path:
        sys.path.insert(0, str(paper_dir))
    cfg_mod = _import_file(paper_dir / "config.py", "bench_init_cfg")
    mod = _import_file(paper_dir / "model.py", "bench_init")
    cfg = cfg_mod.get_config("smoke")
    model = mod.build_model(cfg)
    x = torch.randn(cfg.batch_size, 32)
    return model, lambda m: m(x), f"x{tuple(x.shape)}"


def _factory_layernorm(paper_dir: Path):
    if str(paper_dir) not in sys.path:
        sys.path.insert(0, str(paper_dir))
    cfg_mod = _import_file(paper_dir / "config.py", "bench_ln_cfg")
    mod = _import_file(paper_dir / "model.py", "bench_ln")
    cfg = cfg_mod.get_config("smoke")
    model = mod.build_model(cfg)
    x = torch.randint(0, 16, (cfg.batch_size, 8))
    return model, lambda m: m(x), f"ids{tuple(x.shape)}"


# Generic template factory (config.py + model.py + build_model)
def _factory_template(paper_dir: Path, field_name: str):
    # Ensure intra-paper imports resolve for model.py (from config import ...)
    if str(paper_dir) not in sys.path:
        sys.path.insert(0, str(paper_dir))
    cfg_mod = _import_file(paper_dir / "config.py", f"bench_cfg_{paper_dir.name}")
    model_mod = _import_file(paper_dir / "model.py", f"bench_model_{paper_dir.name}")

    if not hasattr(model_mod, "build_model"):
        raise RuntimeError("no build_model")
    cfg = cfg_mod.get_config("smoke")
    if hasattr(cfg, "device"):
        cfg.device = "cpu"
    model = model_mod.build_model(cfg)

    if field_name == "03_cnn":
        try:
            x = torch.randn(cfg.batch_size, 3, 32, 32)
            out = model(x)
        except Exception:
            x = torch.randn(2, 3, 32, 32)
        return model, lambda m: m(x), f"x{tuple(x.shape)}"

    if field_name == "02_deep_learning_foundations":
        input_size = cfg.model_kwargs.get("input_size", 10) if hasattr(cfg, "model_kwargs") else 10
        x = torch.randn(cfg.batch_size, 10, input_size)
        return model, lambda m: m(x)[0] if isinstance(m(x), tuple) else m(x), f"x{tuple(x.shape)}"

    if field_name == "06_vision_transformers":
        x = torch.randn(cfg.batch_size, 3, 32, 32)
        return model, lambda m: m(x), f"x{tuple(x.shape)}"

    if paper_dir.name == "egnn":
        h = torch.randn(2, 5, 4)
        coords = torch.randn(2, 5, 3)
        adj = torch.ones(2, 5, 5)
        return model, lambda m: m(h, coords, adj)[0], "h,coords,adj"

    if field_name == "09_graph_neural_networks":
        n_nodes = 8
        in_dim = cfg.model_kwargs.get("in_dim", 4) if hasattr(cfg, "model_kwargs") else 4
        x = torch.randn(n_nodes, in_dim)
        adj = torch.eye(n_nodes)
        def _fwd(m, x=x, adj=adj):
            out = m(x, adj)
            return out[0] if isinstance(out, tuple) else out
        return model, _fwd, f"graph({n_nodes},{in_dim})"

    if field_name == "10_reinforcement_learning":
        obs_dim = cfg.model_kwargs.get("obs_dim", 4) if hasattr(cfg, "model_kwargs") else 4
        x = torch.randn(cfg.batch_size, obs_dim)
        return model, lambda m: m(x), f"obs{tuple(x.shape)}"

    if field_name == "07_generative_models":
        name = paper_dir.name
        kw = cfg.model_kwargs if hasattr(cfg, "model_kwargs") else {}
        if name in ("dcgan", "wgan_gp"):
            x = torch.randn(cfg.batch_size, kw.get("latent_dim", 32))
            return model, lambda m: m(x), f"z{tuple(x.shape)}"
        if name == "vq_vae":
            x = torch.rand(cfg.batch_size, 1, 8, 8)
            return model, lambda m: m(x)[0], f"x{tuple(x.shape)}"
        if name in ("ddim", "ddpm"):
            x = torch.rand(cfg.batch_size, 1, kw.get("image_size", 8), kw.get("image_size", 8))
            return model, lambda m: m(x), f"x{tuple(x.shape)}"
        if name == "dit":
            x = torch.randn(cfg.batch_size, 1, 8, 8)
            t = torch.randint(0, 20, (cfg.batch_size,))
            return model, lambda m: m(x, t), f"x{tuple(x.shape)},t"
        if name == "flow_matching":
            x = torch.randn(cfg.batch_size, kw.get("dim", 32))
            return model, lambda m: m(x), f"x{tuple(x.shape)}"
        if name == "consistency_models":
            x = torch.randn(cfg.batch_size, kw.get("dim", 32))
            t = torch.full((cfg.batch_size,), 1.0)
            return model, lambda m: m(x, t), f"x{tuple(x.shape)},t"
        x = torch.randn(cfg.batch_size, 3, 32, 32)
        return model, lambda m: m(x), f"x{tuple(x.shape)}"

    if field_name == "08_self_supervised":
        name = paper_dir.name
        if name in ("simclr", "byol", "dino"):
            x1 = torch.randn(cfg.batch_size, cfg.model_kwargs.get("input_dim", 64))
            x2 = torch.randn(cfg.batch_size, cfg.model_kwargs.get("input_dim", 64))
            def _fwd(m, x1=x1, x2=x2):
                out = m(x1, x2)
                return out[0] if isinstance(out, tuple) else out
            return model, _fwd, f"x1,x2({cfg.batch_size},64)"
        if name == "mae":
            x = torch.randn(cfg.batch_size, 3, 32, 32)
            return model, lambda m: m(x)[0], f"x{tuple(x.shape)}"
        x = torch.randn(cfg.batch_size, 64)
        return model, lambda m: m(x), f"x{tuple(x.shape)}"

    if field_name == "11_adversarial_robustness":
        x = torch.randn(cfg.batch_size, 3, 16, 16)
        return model, lambda m: m(x), f"x{tuple(x.shape)}"

    if field_name == "12_efficient_compression":
        in_dim = cfg.model_kwargs.get("input_dim", 8) if hasattr(cfg, "model_kwargs") else 8
        x = torch.randn(cfg.batch_size, in_dim)
        return model, lambda m: m(x), f"x{tuple(x.shape)}"

    if field_name == "13_multimodal":
        name = paper_dir.name
        if name == "sam":
            imgs = torch.randn(cfg.batch_size, 3, 16, 16)
            pts = torch.rand(cfg.batch_size, 3, 2) * 16
            labs = torch.zeros(cfg.batch_size, 3, dtype=torch.long)
            return model, lambda m: m(imgs, pts, labs), "images,points,labels"
        if name == "llava":
            imgs = torch.randn(cfg.batch_size, 3, 32, 32)
            ids = torch.randint(0, cfg.model_kwargs.get("vocab_size", 32), (cfg.batch_size, 5))
            return model, lambda m: m(imgs, ids), "images,ids"
        x = torch.randn(cfg.batch_size, 3, 32, 32)
        return model, lambda m: m(x), f"x{tuple(x.shape)}"

    if field_name == "14_speech_audio":
        x = torch.randn(cfg.batch_size, 1, 32)
        return model, lambda m: m(x), f"x{tuple(x.shape)}"

    if field_name == "15_time_series":
        if paper_dir.name == "nbeats":
            x = torch.randn(cfg.batch_size, 24)
            return model, lambda m: m(x), f"x{tuple(x.shape)}"
        if paper_dir.name == "informer":
            x = torch.randn(cfg.batch_size, 32)
            return model, lambda m: m(x), f"x{tuple(x.shape)}"
        x = torch.randn(cfg.batch_size, 32, 1)
        return model, lambda m: m(x), f"x{tuple(x.shape)}"

    if paper_dir.name == "transformer":
        src = torch.randint(0, cfg.src_vocab_size, (cfg.batch_size, cfg.max_seq_len))
        tgt = torch.randint(0, cfg.tgt_vocab_size, (cfg.batch_size, cfg.max_seq_len))
        return model, lambda m: m(src, tgt), f"src,tgt({cfg.batch_size},{cfg.max_seq_len})"

    # Fallback: try common inputs
    x = torch.randn(2, 10, 32)
    return model, lambda m: m(x), "x(2,10,32)"


# Registry: relative path -> factory(paper_dir)
FACTORY_REGISTRY: Dict[str, Callable[[Path], Tuple[torch.nn.Module, Callable, str]]] = {
    "05_transformers_llm/deepseekmath": _factory_deepseekmath,
    "05_transformers_llm/bert": _factory_bert,
    "05_transformers_llm/llama": _factory_llama,
    "05_transformers_llm/llama2": _factory_llama2,
    "05_transformers_llm/mistral": _factory_mistral,
    "05_transformers_llm/mixtral": _factory_mixtral,
    "05_transformers_llm/mamba": _factory_mamba,
    "12_efficient_compression/flash_attention_2": _factory_flash,
    "12_efficient_compression/ring_attention": _factory_ring,
    "12_efficient_compression/lora": _factory_lora,
    "12_efficient_compression/qlora": _factory_qlora,
    "12_efficient_compression/mixture_of_depths": _factory_mod,
    "12_efficient_compression/bitnet": _factory_bitnet,
    "12_efficient_compression/dora": _factory_dora,
    "07_generative_models/vae": _factory_vae,
    "07_generative_models/ddpm": _factory_ddpm,
    "08_self_supervised/clip": _factory_clip,
    "05_transformers_llm/gpt_mini": _factory_gpt_mini,
    "05_transformers_llm/dpo": _factory_dpo,
    "04_rnn_sequence/seq2seq_bahdanau": _factory_seq2seq,
    "02_deep_learning_foundations/adamw": _factory_adamw,
    "02_deep_learning_foundations/init_schemes": _factory_init_schemes,
    "02_deep_learning_foundations/layernorm_rmsnorm": _factory_layernorm,
}


def build_benchmark_target(paper_dir: Path):
    """Return (model, forward_fn, input_desc) or raise."""
    rel = str(paper_dir.relative_to(PAPER_DIR))
    if rel in FACTORY_REGISTRY:
        return FACTORY_REGISTRY[rel](paper_dir)

    field_name = rel.split("/")[0]
    if (paper_dir / "model.py").exists() and (paper_dir / "config.py").exists():
        return _factory_template(paper_dir, field_name)

    raise RuntimeError("no torch model entry point")


# ============================================================
# Benchmark measurement
# ============================================================

def bench_model(paper_dir: Path, runs: int = 20, warmup: int = 5, device: str = "cpu") -> dict:
    result = {
        "paper": str(paper_dir.relative_to(PAPER_DIR)),
        "status": "ok",
        "error": None,
    }
    meta = load_meta(paper_dir)
    result["title"] = meta.get("paper", {}).get("title", "")
    result["year"] = meta.get("paper", {}).get("year")
    result["framework"] = meta.get("implementation", {}).get("framework", "")

    try:
        model, forward_fn, input_desc = build_benchmark_target(paper_dir)
        model.eval()
        model.to(device)
        n_params = sum(p.numel() for p in model.parameters())
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # Warmup
        with torch.no_grad():
            for _ in range(warmup):
                forward_fn(model)

        # Latency
        times = []
        with torch.no_grad():
            for _ in range(runs):
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                forward_fn(model)
                if device == "cuda":
                    torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1000.0)

        times_t = torch.tensor(times)
        mean_ms = times_t.mean().item()
        median_ms = times_t.median().item()
        p95_ms = torch.quantile(times_t, 0.95).item()

        # Rough throughput: samples/sec using batch size encoded in input_desc
        batch = 2
        if "(" in input_desc:
            try:
                batch = int(input_desc.split("(")[1].split(",")[0])
            except Exception:
                batch = 2
        throughput = batch / (mean_ms / 1000.0) if mean_ms > 0 else 0.0
        mem_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

        result.update({
            "params": n_params,
            "trainable_params": n_trainable,
            "latency_mean_ms": round(mean_ms, 3),
            "latency_median_ms": round(median_ms, 3),
            "latency_p95_ms": round(p95_ms, 3),
            "throughput_samples_per_sec": round(throughput, 1),
            "peak_rss_mb": round(mem_mb, 1),
            "input": input_desc,
            "config": "smoke",
            "device": device,
        })
    except Exception as e:
        result["status"] = "skipped" if ("no torch model entry point" in str(e) or "no build_model" in str(e)) else "error"
        result["error"] = f"{type(e).__name__}: {e}"
    return result


# ============================================================
# Reporting
# ============================================================

def write_markdown(results: List[dict], path: Path):
    lines = [
        "# Benchmark Results",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Total papers discovered: {len(results)}",
        "",
        "## Summary",
        "",
        "| Paper | Title | Params (M) | Latency mean (ms) | Throughput (samp/s) | Peak RSS (MB) | Input | Device |",
        "|-------|-------|------------|-------------------|---------------------|---------------|-------|--------|",
    ]
    for r in results:
        if r.get("status") != "ok":
            continue
        title = r.get("title", "")[:45].replace("|", "/")
        lines.append(
            f"| {r['paper']} | {title} | {r['params']/1e6:.2f} | {r['latency_mean_ms']:.2f} | "
            f"{r['throughput_samples_per_sec']:.0f} | {r['peak_rss_mb']:.0f} | {r['input']} | {r['device']} |"
        )

    skipped = [r for r in results if r.get("status") != "ok"]
    if skipped:
        lines += ["", "## Skipped / Errors", "", "| Paper | Status | Reason |", "|-------|--------|--------|"]
        for r in skipped:
            reason = (r.get("error") or "")[:120].replace("|", "/")
            lines.append(f"| {r['paper']} | {r['status']} | {reason} |")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--field", default=None)
    parser.add_argument("--paper", default=None)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--write-md", default=None)
    parser.add_argument("--write-json", default=str(RESULTS_DIR / "summary.json"))
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; using CPU")
        args.device = "cpu"

    papers = discover_papers(args.field, args.paper)
    print(f"Discovered {len(papers)} papers")

    results = []
    for i, p in enumerate(papers, 1):
        print(f"[{i}/{len(papers)}] {p.relative_to(PAPER_DIR)} ...", end=" ", flush=True)
        r = bench_model(p, runs=args.runs, warmup=args.warmup, device=args.device)
        results.append(r)
        if r["status"] == "ok":
            print(f"params={r['params']:,} lat={r['latency_mean_ms']}ms")
        else:
            print(f"{r['status']} ({r['error']})")

    out_json = Path(args.write_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": args.device,
        "runs": args.runs,
        "torch_version": torch.__version__,
        "results": results,
    }
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_json}")

    md_path = Path(args.write_md) if args.write_md else (ROOT / "docs" / "BENCHMARKS.md")
    write_markdown(results, md_path)


if __name__ == "__main__":
    main()