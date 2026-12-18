#!/usr/bin/env python3
"""
Run benchmarks for all paper implementations.

Usage:
    python scripts/run_benchmarks.py --all --write-md docs/BENCHMARKS.md
    python scripts/run_benchmarks.py --field 03_cnn --config paper
    python scripts/run_benchmarks.py --paper 03_cnn/resnet --runs 200
"""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple, Optional

ROOT = Path(__file__).parent.parent
PAPER_DIR = ROOT / "paper_implementations"
BENCHMARK_DIR = ROOT / "benchmarks" / "results"


def find_paper_modules(field: str = None, paper: str = None) -> List[Tuple[str, Path]]:
    """Find all paper module directories."""
    modules = []

    if paper:
        # Specific paper: field/slug or field/subdir/slug
        parts = paper.split("/")
        if len(parts) == 2:
            search_dir = PAPER_DIR / parts[0] / parts[1]
        elif len(parts) == 3:
            search_dir = PAPER_DIR / parts[0] / parts[1] / parts[2]
        else:
            raise ValueError(f"Invalid paper format: {paper}. Use field/slug or field/subdir/slug")
        if search_dir.exists():
            modules.append((paper.replace("/", "."), search_dir))
    else:
        search_dirs = [PAPER_DIR / field] if field else [d for d in PAPER_DIR.iterdir() if d.is_dir()]

        for search_dir in search_dirs:
            if not search_dir.exists():
                continue

            for item in search_dir.rglob("*"):
                if item.is_dir() and item.name not in ["_template", "__pycache__", ".git"]:
                    if (item / "benchmark.py").exists() or (item / "model.py").exists():
                        rel = item.relative_to(ROOT)
                        module_name = str(rel).replace("/", ".")
                        modules.append((module_name, item))

    return sorted(modules)


def run_paper_benchmark(paper_path: Path, config_name: str, device: str, runs: int, duration: float) -> Optional[dict]:
    """Run benchmark for a single paper."""
    try:
        sys.path.insert(0, str(paper_path.parent))

        # Import benchmark module
        bench_spec = importlib.util.spec_from_file_location("benchmark", paper_path / "benchmark.py")
        if not bench_spec or not bench_spec.loader:
            return None

        bench_module = importlib.util.module_from_spec(bench_spec)
        bench_spec.loader.exec_module(bench_module)

        # Call run_benchmark if it exists, otherwise call main with args
        if hasattr(bench_module, "run_benchmark"):
            # Need to import config first
            config_spec = importlib.util.spec_from_file_location("config", paper_path / "config.py")
            config_module = importlib.util.module_from_spec(config_spec)
            config_spec.loader.exec_module(config_module)

            config = config_module.get_config(config_name)
            if device:
                config.device = device

            # Validate device
            import torch
            if config.device == "cuda" and not torch.cuda.is_available():
                config.device = "cpu"

            results = bench_module.run_benchmark(config, runs=runs, duration_sec=duration)
            return results
        elif hasattr(bench_module, "main"):
            # Simulate command line
            old_argv = sys.argv
            sys.argv = ["benchmark.py", f"--config={config_name}", f"--runs={runs}", f"--duration={duration}"]
            if device:
                sys.argv.append(f"--device={device}")
            try:
                bench_module.main()
            except SystemExit:
                pass
            finally:
                sys.argv = old_argv
            # Can't capture results easily this way
            return None
    except Exception as e:
        print(f"  Error: {type(e).__name__}: {e}")
        return None

    return None


def generate_markdown(results: List[dict], output_path: Path):
    """Generate markdown table from benchmark results."""
    lines = [
        "# Benchmark Results",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Total papers: {len(results)}",
        "",
        "## Summary",
        "",
        "| Model | Params (M) | FLOPs (G) | Latency (ms) | Throughput (samples/s) | Peak Mem (MB) | Device | Config |",
        "|-------|------------|-----------|--------------|------------------------|---------------|--------|--------|",
    ]

    for r in results:
        if not r:
            continue
        model = r.get("model_class", r.get("paper_slug", "unknown"))
        params = r.get("params", 0)
        flops = r.get("flops_g", 0)
        latency = r.get("latency", {}).get("mean_ms", 0) if isinstance(r.get("latency"), dict) else 0
        throughput = r.get("throughput_samples_per_sec", 0)
        mem = r.get("peak_memory_mb", 0)
        device = r.get("device", "unknown")
        config = r.get("config", "unknown")

        lines.append(f"| {model} | {params/1e6:.1f} | {flops:.2f} | {latency:.1f} | {throughput:.0f} | {mem:.0f} | {device} | {config} |")

    output_path.write_text("\n".join(lines))
    print(f"Markdown written to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Run benchmarks for paper implementations")
    parser.add_argument("--all", action="store_true", help="Run all papers")
    parser.add_argument("--field", help="Specific field (e.g., 03_cnn)")
    parser.add_argument("--paper", help="Specific paper (field/slug or field/subdir/slug)")
    parser.add_argument("--config", default="paper", help="Config name (smoke, dev, paper)")
    parser.add_argument("--device", default=None, help="Override device (cpu, cuda)")
    parser.add_argument("--runs", type=int, default=100, help="Latency measurement runs")
    parser.add_argument("--duration", type=float, default=5.0, help="Throughput duration (sec)")
    parser.add_argument("--write-md", help="Write markdown summary to file")
    parser.add_argument("--output-dir", default=str(BENCHMARK_DIR), help="Output directory for JSON results")
    parser.add_argument("--list", action="store_true", help="List papers without running")
    args = parser.parse_args()

    if not args.all and not args.field and not args.paper and not args.list:
        parser.error("Specify --all, --field, --paper, or --list")

    modules = find_paper_modules(args.field, args.paper)

    if not modules:
        print("No papers found")
        return

    print(f"Found {len(modules)} paper(s)")

    if args.list:
        for name, path in modules:
            print(f"  {name} ({path.relative_to(ROOT)})")
        return

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    for i, (module_name, paper_path) in enumerate(modules, 1):
        rel = paper_path.relative_to(ROOT)
        print(f"\n[{i}/{len(modules)}] {rel} (config={args.config})")

        results = run_paper_benchmark(paper_path, args.config, args.device, args.runs, args.duration)

        if results:
            # Save individual result
            field_slug = rel.parts[1] if len(rel.parts) > 1 else "unknown"
            paper_slug = rel.parts[-1]
            out_file = output_dir / field_slug / paper_slug / f"{args.config}.json"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(json.dumps(results, indent=2))
            print(f"  ✅ Saved to {out_file}")
            all_results.append(results)
        else:
            print(f"  ⚠️  No results (benchmark.py may be missing or failed)")

    # Generate markdown if requested
    if args.write_md and all_results:
        generate_markdown(all_results, Path(args.write_md))

    print(f"\nDone. {len(all_results)}/{len(modules)} papers produced results.")


if __name__ == "__main__":
    main()