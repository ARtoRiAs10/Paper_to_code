#!/usr/bin/env python3
"""
Benchmark script for Transformer.

Measures:
- Parameters (total, non-embedding)
- FLOPs (forward + backward)
- Throughput (tokens/sec)
- Latency (ms/token)
- Memory usage
"""

import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))

from config import get_config, Config, CONFIGS
from model import Transformer, build_model


def count_parameters(model: nn.Module) -> dict:
    """Count total and non-embedding parameters."""
    total = sum(p.numel() for p in model.parameters())
    non_emb = total
    # Subtract embedding parameters
    for name, param in model.named_parameters():
        if "embedding" in name.lower() or "embeddings" in name.lower():
            non_emb -= param.numel()
    return {"total": total, "non_embedding": non_emb}


def estimate_flops(model: nn.Module, config: Config) -> dict:
    """
    Estimate FLOPs for Transformer forward pass.
    
    Based on paper: 6*N*H*D^2 for attention + 2*N*D*D_ff for FFN
    where N=seq_len, H=num_heads, D=d_model, D_ff=ffn_dim
    """
    d_model = config.model_kwargs.get("d_model", 512)
    num_layers = config.model_kwargs.get("num_layers", 6)
    num_heads = config.model_kwargs.get("num_heads", 8)
    d_ff = config.model_kwargs.get("d_ff", 2048)
    seq_len = config.max_seq_len
    batch_size = config.batch_size
    
    # Per layer FLOPs (forward only)
    # Attention: 4 * batch * seq_len * d_model^2 (Q,K,V,O projections + attention)
    # FFN: 2 * batch * seq_len * d_model * d_ff
    attn_flops = 4 * batch_size * seq_len * d_model * d_model
    ffn_flops = 2 * batch_size * seq_len * d_model * d_ff
    per_layer_flops = attn_flops + ffn_flops
    
    # Encoder + Decoder = 2 * num_layers
    total_forward_flops = 2 * num_layers * per_layer_flops
    total_backward_flops = 2 * total_forward_flops  # approx 2x for backward
    
    return {
        "forward_gflops": total_forward_flops / 1e9,
        "backward_gflops": total_backward_flops / 1e9,
        "total_gflops": (total_forward_flops + total_backward_flops) / 1e9,
    }


def benchmark_throughput(model: Transformer, config: Config, device: torch.device, warmup: int = 10, runs: int = 50) -> dict:
    """Benchmark forward/backward throughput."""
    model = model.to(device)
    model.train()
    
    src = torch.randint(0, config.src_vocab_size, (config.batch_size, config.max_seq_len), device=device)
    tgt = torch.randint(0, config.tgt_vocab_size, (config.batch_size, config.max_seq_len), device=device)
    tgt_input = tgt[:, :-1]
    tgt_target = tgt[:, 1:]
    
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    # Warmup
    for _ in range(warmup):
        logits = model(src, tgt_input)
        loss = criterion(logits.view(-1, logits.size(-1)), tgt_target.view(-1))
        loss.backward()
        optimizer.zero_grad(set_to_none=True)
    
    if device.type == "cuda":
        torch.cuda.synchronize()
    
    # Benchmark forward + backward
    start = time.perf_counter()
    for _ in range(runs):
        logits = model(src, tgt_input)
        loss = criterion(logits.view(-1, logits.size(-1)), tgt_target.view(-1))
        loss.backward()
        optimizer.zero_grad(set_to_none=True)
    
    if device.type == "cuda":
        torch.cuda.synchronize()
    
    elapsed = time.perf_counter() - start
    tokens_per_batch = config.batch_size * config.max_seq_len
    total_tokens = tokens_per_batch * runs
    
    return {
        "time_per_step_ms": (elapsed / runs) * 1000,
        "tokens_per_sec": total_tokens / elapsed,
        "steps_per_sec": runs / elapsed,
    }


def benchmark_inference(model: Transformer, config: Config, device: torch.device, runs: int = 100) -> dict:
    """Benchmark inference (forward only, no gradients)."""
    model = model.to(device)
    model.eval()
    
    src = torch.randint(0, config.src_vocab_size, (1, config.max_seq_len), device=device)
    tgt = torch.randint(0, config.tgt_vocab_size, (1, config.max_seq_len), device=device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(src, tgt)
    
    if device.type == "cuda":
        torch.cuda.synchronize()
    
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(runs):
            _ = model(src, tgt)
    
    if device.type == "cuda":
        torch.cuda.synchronize()
    
    elapsed = time.perf_counter() - start
    
    return {
        "inference_latency_ms": (elapsed / runs) * 1000,
        "inference_throughput": runs / elapsed,
    }


def benchmark_memory(model: Transformer, config: Config, device: torch.device) -> dict:
    """Benchmark memory usage."""
    if device.type != "cuda":
        return {"allocated_mb": 0, "reserved_mb": 0, "peak_mb": 0}
    
    model = model.to(device)
    model.train()
    
    src = torch.randint(0, config.src_vocab_size, (config.batch_size, config.max_seq_len), device=device)
    tgt = torch.randint(0, config.tgt_vocab_size, (config.batch_size, config.max_seq_len), device=device)
    
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    logits = model(src, tgt)
    loss = logits.mean()
    loss.backward()
    
    allocated = torch.cuda.memory_allocated() / 1024**2
    reserved = torch.cuda.memory_reserved() / 1024**2
    peak = torch.cuda.max_memory_allocated() / 1024**2
    
    return {
        "allocated_mb": allocated,
        "reserved_mb": reserved,
        "peak_mb": peak,
    }


def run_benchmarks():
    """Run benchmarks for all configs."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print("=" * 80)
    
    results = {}
    
    for config_name in ["smoke", "dev", "base", "big"]:
        if config_name not in CONFIGS:
            continue
            
        config = get_config(config_name)
        config.device = device.type
        
        print(f"\n{'='*80}")
        print(f"Config: {config_name}")
        print(f"{'='*80}")
        
        model = build_model(config)
        params = count_parameters(model)
        flops = estimate_flops(model, config)
        
        print(f"Parameters: {params['total']:,} (non-emb: {params['non_embedding']:,})")
        print(f"Estimated FLOPs: Forward={flops['forward_gflops']:.2f} GFLOPs, Total={flops['total_gflops']:.2f} GFLOPs")
        
        # Throughput
        try:
            throughput = benchmark_throughput(model, config, device)
            print(f"Train throughput: {throughput['tokens_per_sec']:,.0f} tokens/sec ({throughput['time_per_step_ms']:.1f} ms/step)")
        except Exception as e:
            print(f"Train throughput failed: {e}")
            throughput = {}
        
        # Inference
        try:
            inference = benchmark_inference(model, config, device)
            print(f"Inference latency: {inference['inference_latency_ms']:.1f} ms ({inference['inference_throughput']:.1f} seq/sec)")
        except Exception as e:
            print(f"Inference failed: {e}")
            inference = {}
        
        # Memory
        try:
            memory = benchmark_memory(model, config, device)
            print(f"Memory: Allocated={memory['allocated_mb']:.0f} MB, Peak={memory['peak_mb']:.0f} MB")
        except Exception as e:
            print(f"Memory failed: {e}")
            memory = {}
        
        results[config_name] = {
            "params": params,
            "flops": flops,
            "throughput": throughput,
            "inference": inference,
            "memory": memory,
        }
        
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    
    # Summary table
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"{'Config':<10} {'Params(M)':<12} {'FLOPs(G)':<12} {'Train tok/s':<15} {'Infer ms':<12} {'Peak Mem(MB)':<12}")
    print("-" * 80)
    
    for name, r in results.items():
        params_m = r['params']['total'] / 1e6
        flops_g = r['flops']['total_gflops']
        train_toks = r['throughput'].get('tokens_per_sec', 0)
        infer_ms = r['inference'].get('inference_latency_ms', 0)
        peak_mem = r['memory'].get('peak_mb', 0)
        
        print(f"{name:<10} {params_m:<12.1f} {flops_g:<12.2f} {train_toks:<15,.0f} {infer_ms:<12.1f} {peak_mem:<12.0f}")
    
    return results


if __name__ == "__main__":
    run_benchmarks()