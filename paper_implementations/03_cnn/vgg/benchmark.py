#!/usr/bin/env python3
"""
Benchmark script for VGG.

Measures:
- Parameters
- FLOPs (MACs)
- Latency (ms)
- Throughput (samples/sec)
- Peak memory (MB)

Usage:
    python benchmark.py --config smoke
    python benchmark.py --config cifar10 --device cuda --runs 100
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from config import get_config, Config
from model import VGG, build_model


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_flops(model: torch.nn.Module, input_shape: tuple, device: torch.device) -> float:
    """Estimate FLOPs using fvcore or thop if available."""
    try:
        from fvcore.nn import FlopCountAnalysis
        dummy_input = torch.randn(*input_shape, device=device)
        flops = FlopCountAnalysis(model, dummy_input).total()
        return flops / 1e9  # GFLOPs
    except ImportError:
        pass

    try:
        from thop import profile
        dummy_input = torch.randn(*input_shape, device=device)
        macs, _ = profile(model, inputs=(dummy_input,), verbose=False)
        return macs * 2 / 1e9  # FLOPs ≈ 2×MACs
    except ImportError:
        pass

    return 0.0


def measure_latency(model: torch.nn.Module, input_shape: tuple, device: torch.device,
                    warmup: int = 10, runs: int = 100) -> dict:
    """Measure latency statistics."""
    model.eval()
    dummy_input = torch.randn(*input_shape, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy_input)

    # Synchronize
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Timed runs
    times = []
    with torch.no_grad():
        for _ in range(runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            _ = model(dummy_input)
            if device.type == "cuda":
                torch.cuda.synchronize()
            end = time.perf_counter()
            times.append((end - start) * 1000)  # ms

    times = torch.tensor(times)
    return {
        "mean_ms": times.mean().item(),
        "median_ms": times.median().item(),
        "std_ms": times.std().item(),
        "min_ms": times.min().item(),
        "max_ms": times.max().item(),
        "p95_ms": times.kthvalue(int(0.95 * len(times))).values.item(),
        "p99_ms": times.kthvalue(int(0.99 * len(times))).values.item(),
    }


def measure_throughput(model: torch.nn.Module, input_shape: tuple, device: torch.device,
                       duration_sec: float = 5.0) -> float:
    """Measure throughput (samples/sec) over a fixed duration."""
    model.eval()
    dummy_input = torch.randn(*input_shape, device=device)

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    count = 0
    with torch.no_grad():
        while time.perf_counter() - start < duration_sec:
            _ = model(dummy_input)
            count += input_shape[0]
            if device.type == "cuda":
                torch.cuda.synchronize()

    elapsed = time.perf_counter() - start
    return count / elapsed  # samples/sec


def measure_peak_memory(model: torch.nn.Module, input_shape: tuple, device: torch.device) -> float:
    """Measure peak GPU memory during forward+backward (MB)."""
    if device.type != "cuda":
        return 0.0

    model.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    x = torch.randn(*input_shape, device=device, requires_grad=True)
    target = torch.randint(0, 10, (input_shape[0],), device=device)

    output = model(x)
    loss = torch.nn.CrossEntropyLoss()(output, target)
    loss.backward()

    peak_bytes = torch.cuda.max_memory_allocated(device)
    return peak_bytes / (1024 ** 2)  # MB


def get_input_shape(config: Config) -> tuple:
    """Return input shape for benchmarking."""
    # For CIFAR: (batch, 3, 32, 32)
    # For ImageNet: (batch, 3, 224, 224)
    if config.dataset == "imagenet":
        return (config.batch_size, 3, 224, 224)
    else:
        return (config.batch_size, 3, 32, 32)


def run_benchmark(config: Config, runs: int = 100, duration_sec: float = 5.0) -> dict:
    """Run all benchmarks and return results dict."""
    device = torch.device(config.device)
    print(f"Benchmarking VGG-{config.model_kwargs.get('variant', 'D')} on {device}...")

    # Build model
    model = build_model(config).to(device)
    model.eval()

    input_shape = get_input_shape(config)
    print(f"Input shape: {input_shape}")

    # Parameters
    params = count_parameters(model)
    print(f"Parameters: {params:,}")

    # FLOPs
    flops_g = count_flops(model, input_shape, device)
    if flops_g > 0:
        print(f"FLOPs: {flops_g:.2f} G")

    # Latency
    print(f"Measuring latency ({runs} runs)...")
    latency = measure_latency(model, input_shape, device, runs=runs)
    print(f"  Mean: {latency['mean_ms']:.2f} ms | Median: {latency['median_ms']:.2f} ms | P95: {latency['p95_ms']:.2f} ms")

    # Throughput
    print(f"Measuring throughput ({duration_sec}s)...")
    throughput = measure_throughput(model, input_shape, device, duration_sec)
    print(f"  Throughput: {throughput:.0f} samples/sec")

    # Memory
    if device.type == "cuda":
        print("Measuring peak memory...")
        peak_mem = measure_peak_memory(model, input_shape, device)
        print(f"  Peak memory: {peak_mem:.0f} MB")
    else:
        peak_mem = 0.0

    return {
        "config": config.name,
        "device": config.device,
        "input_shape": list(input_shape),
        "params": params,
        "flops_g": flops_g,
        "latency": latency,
        "throughput_samples_per_sec": throughput,
        "peak_memory_mb": peak_mem,
        "variant": config.model_kwargs.get("variant", "D"),
        "batch_norm": config.model_kwargs.get("batch_norm", False),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark VGG")
    parser.add_argument("--config", default="smoke", choices=list(__import__("config").CONFIGS.keys()))
    parser.add_argument("--device", default=None, help="Override device (cpu, cuda)")
    parser.add_argument("--runs", type=int, default=100, help="Number of latency runs")
    parser.add_argument("--duration", type=float, default=5.0, help="Throughput measurement duration (sec)")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file")
    args = parser.parse_args()

    config = get_config(args.config)
    if args.device:
        config.device = args.device

    # Validate device
    if config.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        config.device = "cpu"

    results = run_benchmark(config, runs=args.runs, duration_sec=args.duration)

    # Add metadata
    results.update({
        "model_class": "VGG",
        "paper_slug": "vgg",
        "commit": get_git_commit(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
    })

    # Output
    output_json = json.dumps(results, indent=2)
    if args.output:
        Path(args.output).write_text(output_json)
        print(f"\nResults saved to {args.output}")
    else:
        print("\n--- RESULTS ---")
        print(output_json)


def get_git_commit() -> str:
    """Get current git commit hash."""
    try:
        import subprocess
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, cwd=Path(__file__).parent
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "unknown"


if __name__ == "__main__":
    main()