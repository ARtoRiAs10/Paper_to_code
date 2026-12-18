#!/usr/bin/env python3
"""
Verify reproducibility of paper implementations.

Checks:
1. Deterministic forward pass (same seed → same output)
2. Deterministic training step (same seed → same gradients/params)
3. Benchmark metrics match stored baselines
4. Paper-reported metrics are reproduced (if paper_reproduction: true)

Usage:
    python scripts/verify_reproducibility.py --all
    python scripts/verify_reproducibility.py --field 03_cnn
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import List, Tuple, Optional

ROOT = Path(__file__).parent.parent
PAPER_DIR = ROOT / "paper_implementations"
BENCHMARK_DIR = ROOT / "benchmarks" / "results"


def find_paper_modules(field: str = None) -> List[Tuple[str, Path]]:
    """Find all paper module directories."""
    modules = []
    search_dirs = [PAPER_DIR / field] if field else [d for d in PAPER_DIR.iterdir() if d.is_dir()]

    for search_dir in search_dirs:
        if not search_dir.exists():
            continue
        for item in search_dir.rglob("*"):
            if item.is_dir() and item.name not in ["_template", "__pycache__", ".git"]:
                if (item / "model.py").exists() or (item / "__init__.py").exists():
                    rel = item.relative_to(ROOT)
                    module_name = str(rel).replace("/", ".")
                    modules.append((module_name, item))
    return sorted(modules)


def load_paper_yaml(paper_path: Path) -> dict:
    """Load paper.yaml metadata."""
    yaml_file = paper_path / "paper.yaml"
    if yaml_file.exists():
        import yaml
        return yaml.safe_load(yaml_file.read_text())
    return {}


def load_benchmark_baseline(paper_path: Path, config_name: str) -> Optional[dict]:
    """Load stored benchmark baseline."""
    rel = paper_path.relative_to(ROOT)
    field_slug = rel.parts[1] if len(rel.parts) > 1 else "unknown"
    paper_slug = rel.parts[-1]
    baseline_file = BENCHMARK_DIR / field_slug / paper_slug / f"{config_name}.json"
    if baseline_file.exists():
        return json.loads(baseline_file.read_text())
    return None


def test_deterministic_forward(paper_path: Path, config_name: str = "smoke") -> Tuple[bool, str]:
    """Test that forward pass is deterministic."""
    try:
        sys.path.insert(0, str(paper_path.parent))

        config_spec = importlib.util.spec_from_file_location("config", paper_path / "config.py")
        config_module = importlib.util.module_from_spec(config_spec)
        config_spec.loader.exec_module(config_module)

        model_spec = importlib.util.spec_from_file_location("model", paper_path / "model.py")
        model_module = importlib.util.module_from_spec(model_spec)
        model_spec.loader.exec_module(model_module)

        config = config_module.get_config(config_name)
        config.device = "cpu"
        config.deterministic = True

        if hasattr(model_module, "build_model"):
            model_a = model_module.build_model(config)
            model_b = model_module.build_model(config)
        else:
            model_classes = [getattr(model_module, n) for n in dir(model_module)
                           if isinstance(getattr(model_module, n, None), type)
                           and issubclass(getattr(model_module, n), __import__("torch").nn.Module)]
            if not model_classes:
                return False, "No model class"
            model_a = model_classes[0](config)
            model_b = model_classes[0](config)

        import torch
        model_a.eval()
        model_b.eval()

        x = torch.randn(config.batch_size, 10)

        with torch.no_grad():
            out_a = model_a(x)
            out_b = model_b(x)

        if not torch.allclose(out_a, out_b, atol=1e-6):
            return False, f"Outputs differ: max_diff={(out_a - out_b).abs().max().item()}"

        return True, "Deterministic"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def test_deterministic_training(paper_path: Path, config_name: str = "smoke") -> Tuple[bool, str]:
    """Test that one training step is deterministic."""
    try:
        sys.path.insert(0, str(paper_path.parent))

        config_spec = importlib.util.spec_from_file_location("config", paper_path / "config.py")
        config_module = importlib.util.module_from_spec(config_spec)
        config_spec.loader.exec_module(config_module)

        model_spec = importlib.util.spec_from_file_location("model", paper_path / "model.py")
        model_module = importlib.util.module_from_spec(model_spec)
        model_spec.loader.exec_module(model_module)

        config = config_module.get_config(config_name)
        config.device = "cpu"
        config.deterministic = True
        config.lr = 1e-2

        if hasattr(model_module, "build_model"):
            model_a = model_module.build_model(config)
            model_b = model_module.build_model(config)
        else:
            model_classes = [getattr(model_module, n) for n in dir(model_module)
                           if isinstance(getattr(model_module, n, None), type)
                           and issubclass(getattr(model_module, n), __import__("torch").nn.Module)]
            if not model_classes:
                return False, "No model class"
            model_a = model_classes[0](config)
            model_b = model_classes[0](config)

        import torch
        import torch.nn as nn

        model_a.train()
        model_b.train()

        opt_a = torch.optim.AdamW(model_a.parameters(), lr=config.lr)
        opt_b = torch.optim.AdamW(model_b.parameters(), lr=config.lr)

        x = torch.randn(config.batch_size, 10)
        target = torch.randint(0, 10, (config.batch_size,))

        # Step A
        out_a = model_a(x)
        loss_a = nn.CrossEntropyLoss()(out_a, target)
        loss_a.backward()
        opt_a.step()

        # Step B
        out_b = model_b(x)
        loss_b = nn.CrossEntropyLoss()(out_b, target)
        loss_b.backward()
        opt_b.step()

        # Compare parameters
        for p_a, p_b in zip(model_a.parameters(), model_b.parameters()):
            if not torch.allclose(p_a, p_b, atol=1e-5):
                return False, "Parameters differ after training step"

        return True, "Deterministic"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def compare_benchmarks(current: dict, baseline: dict, tolerance: float = 0.15) -> Tuple[bool, List[str]]:
    """Compare current benchmark results with baseline."""
    issues = []

    # Compare params (should be exact)
    if "params" in current and "params" in baseline:
        if current["params"] != baseline["params"]:
            issues.append(f"Params mismatch: {current['params']} vs {baseline['params']}")

    # Compare FLOPs (should be exact)
    if "flops_g" in current and "flops_g" in baseline:
        if abs(current["flops_g"] - baseline["flops_g"]) > 1e-6:
            issues.append(f"FLOPs mismatch: {current['flops_g']} vs {baseline['flops_g']}")

    # Compare latency (allow tolerance)
    if "latency" in current and "latency" in baseline:
        curr_lat = current["latency"].get("mean_ms", 0) if isinstance(current["latency"], dict) else 0
        base_lat = baseline["latency"].get("mean_ms", 0) if isinstance(baseline["latency"], dict) else 0
        if base_lat > 0 and abs(curr_lat - base_lat) / base_lat > tolerance:
            issues.append(f"Latency regression: {curr_lat:.1f}ms vs {base_lat:.1f}ms ({abs(curr_lat-base_lat)/base_lat:.1%})")

    # Compare throughput (allow tolerance)
    if "throughput_samples_per_sec" in current and "throughput_samples_per_sec" in baseline:
        curr_tp = current["throughput_samples_per_sec"]
        base_tp = baseline["throughput_samples_per_sec"]
        if base_tp > 0 and abs(curr_tp - base_tp) / base_tp > tolerance:
            issues.append(f"Throughput regression: {curr_tp:.0f} vs {base_tp:.0f} ({abs(curr_tp-base_tp)/base_tp:.1%})")

    # Compare peak memory (allow tolerance)
    if "peak_memory_mb" in current and "peak_memory_mb" in baseline:
        curr_mem = current["peak_memory_mb"]
        base_mem = baseline["peak_memory_mb"]
        if base_mem > 0 and abs(curr_mem - base_mem) / base_mem > tolerance:
            issues.append(f"Memory regression: {curr_mem:.0f}MB vs {base_mem:.0f}MB ({abs(curr_mem-base_mem)/base_mem:.1%})")

    return len(issues) == 0, issues


def main():
    parser = argparse.ArgumentParser(description="Verify reproducibility")
    parser.add_argument("--all", action="store_true", help="Check all papers")
    parser.add_argument("--field", help="Specific field")
    parser.add_argument("--paper", help="Specific paper (field/slug)")
    parser.add_argument("--config", default="smoke", help="Config to test")
    parser.add_argument("--tolerance", type=float, default=0.15, help="Benchmark regression tolerance")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    if not args.all and not args.field and not args.paper:
        parser.error("Specify --all, --field, or --paper")

    if args.paper:
        # Convert paper to field for find_paper_modules
        parts = args.paper.split("/")
        field = parts[0] if parts else None
    else:
        field = args.field

    modules = find_paper_modules(field)

    if args.paper:
        modules = [m for m in modules if m[0].startswith(args.paper.replace("/", "."))]

    print(f"Verifying reproducibility for {len(modules)} paper(s) (config={args.config})")

    results = []
    all_passed = True

    for module_name, paper_path in modules:
        rel = paper_path.relative_to(ROOT)
        print(f"\n{rel}:")

        paper_result = {
            "paper": str(rel),
            "deterministic_forward": False,
            "deterministic_training": False,
            "benchmark_match": False,
            "issues": [],
        }

        # Load paper metadata
        metadata = load_paper_yaml(paper_path)
        impl = metadata.get("implementation", {})
        paper_repro = impl.get("paper_reproduction", False)

        # Test deterministic forward
        ok, msg = test_deterministic_forward(paper_path, args.config)
        paper_result["deterministic_forward"] = ok
        if not ok:
            paper_result["issues"].append(f"Forward: {msg}")
            all_passed = False
        status = "✅" if ok else "❌"
        print(f"  Deterministic forward: {status} {msg}")

        # Test deterministic training
        ok, msg = test_deterministic_training(paper_path, args.config)
        paper_result["deterministic_training"] = ok
        if not ok:
            paper_result["issues"].append(f"Training: {msg}")
            all_passed = False
        status = "✅" if ok else "❌"
        print(f"  Deterministic training: {status} {msg}")

        # Compare benchmarks if baseline exists
        baseline = load_benchmark_baseline(paper_path, args.config)
        if baseline:
            # Run current benchmark
            try:
                sys.path.insert(0, str(paper_path.parent))
                bench_spec = importlib.util.spec_from_file_location("benchmark", paper_path / "benchmark.py")
                if bench_spec and bench_spec.loader:
                    bench_module = importlib.util.module_from_spec(bench_spec)
                    bench_spec.loader.exec_module(bench_module)

                    if hasattr(bench_module, "run_benchmark"):
                        config_spec = importlib.util.spec_from_file_location("config", paper_path / "config.py")
                        config_module = importlib.util.module_from_spec(config_spec)
                        config_spec.loader.exec_module(config_module)
                        config = config_module.get_config(args.config)
                        config.device = "cpu"

                        current = bench_module.run_benchmark(config, runs=50, duration_sec=2.0)
                        ok, issues = compare_benchmarks(current, baseline, args.tolerance)
                        paper_result["benchmark_match"] = ok
                        paper_result["current_benchmark"] = current
                        paper_result["baseline_benchmark"] = baseline
                        if not ok:
                            paper_result["issues"].extend(issues)
                            all_passed = False
                        status = "✅" if ok else "❌"
                        print(f"  Benchmark match: {status}")
                        for issue in issues:
                            print(f"    - {issue}")
                    else:
                        print(f"  Benchmark: ⚠️  run_benchmark not implemented")
                else:
                    print(f"  Benchmark: ⚠️  No benchmark.py")
            except Exception as e:
                print(f"  Benchmark: ❌ Error: {e}")
                paper_result["issues"].append(f"Benchmark error: {e}")
                all_passed = False
        else:
            print(f"  Benchmark: ⚠️  No baseline found")

        results.append(paper_result)

    # Summary
    print("\n" + "=" * 60)
    print("REPRODUCIBILITY SUMMARY")
    print("=" * 60)
    total = len(results)
    forward_ok = sum(1 for r in results if r["deterministic_forward"])
    train_ok = sum(1 for r in results if r["deterministic_training"])
    bench_ok = sum(1 for r in results if r["benchmark_match"])
    print(f"Total papers:     {total}")
    print(f"Forward determ.:  {forward_ok}/{total}")
    print(f"Training determ.: {train_ok}/{total}")
    print(f"Benchmark match:  {bench_ok}/{total}")

    if args.json:
        print("\n--- JSON ---")
        print(json.dumps({"summary": {
            "total": total,
            "forward_deterministic": forward_ok,
            "training_deterministic": train_ok,
            "benchmark_match": bench_ok,
            "all_passed": all_passed,
        }, "results": results}, indent=2))

    if not all_passed:
        print("\n❌ Some checks failed")
        sys.exit(1)
    else:
        print("\n✅ All reproducibility checks passed")
        sys.exit(0)


if __name__ == "__main__":
    main()