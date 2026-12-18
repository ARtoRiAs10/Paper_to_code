#!/usr/bin/env python3
"""
Smoke test all paper implementations.

Runs quick CPU tests for each paper:
- Import test
- Forward pass test
- Overfit-one-batch test (optional)

Usage:
    python scripts/smoke_test_all.py --tier cpu
    python scripts/smoke_test_all.py --field 03_cnn
    python scripts/smoke_test_all.py --list
"""

import argparse
import importlib
import importlib.util
import sys
import time
import traceback
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).parent.parent
PAPER_DIR = ROOT / "paper_implementations"


def find_paper_modules(field: str = None) -> List[Tuple[str, Path]]:
    """Find all paper module directories."""
    modules = []

    search_dirs = [PAPER_DIR / field] if field else [d for d in PAPER_DIR.iterdir() if d.is_dir()]

    for search_dir in search_dirs:
        if not search_dir.exists():
            continue

        # Handle nested subdirs (e.g., RL subdirs)
        for item in search_dir.rglob("*"):
            if item.is_dir() and item.name not in ["_template", "__pycache__", ".git"]:
                # Check if it has a model.py or __init__.py
                if (item / "model.py").exists() or (item / "__init__.py").exists():
                    # Get relative path as module name
                    rel = item.relative_to(ROOT)
                    module_name = str(rel).replace("/", ".")
                    modules.append((module_name, item))

    return sorted(modules)


def test_import(module_name: str, paper_path: Path) -> Tuple[bool, str]:
    """Test that the module can be imported."""
    try:
        # Add paper directory to path
        sys.path.insert(0, str(paper_path.parent))
        sys.path.insert(0, str(paper_path))

        # Try importing __init__.py first
        init_file = paper_path / "__init__.py"
        if init_file.exists():
            spec = importlib.util.spec_from_file_location(
                "paper_module",
                init_file
            )
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return True, "OK"

        # Fallback: try importing model.py directly
        model_file = paper_path / "model.py"
        if model_file.exists():
            spec = importlib.util.spec_from_file_location(
                "paper_model",
                model_file
            )
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return True, "OK (model.py only)"

        # Fallback: try any .py file
        for py_file in paper_path.glob("*.py"):
            if py_file.name not in ["test_model.py", "train.py", "eval.py", "inference.py", "benchmark.py", "config.py"]:
                spec = importlib.util.spec_from_file_location(
                    f"paper_{py_file.stem}",
                    py_file
                )
                if spec and spec.loader:
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    return True, f"OK ({py_file.name})"

        return False, "No importable Python module found"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def test_forward(module_name: str, paper_path: Path) -> Tuple[bool, str]:
    """Test forward pass with smoke config."""
    try:
        sys.path.insert(0, str(paper_path.parent))

        # Import config and model
        config_spec = importlib.util.spec_from_file_location("config", paper_path / "config.py")
        config_module = importlib.util.module_from_spec(config_spec)
        config_spec.loader.exec_module(config_module)

        model_spec = importlib.util.spec_from_file_location("model", paper_path / "model.py")
        model_module = importlib.util.module_from_spec(model_spec)
        model_spec.loader.exec_module(model_module)

        # Get smoke config
        config = config_module.get_config("smoke")
        config.device = "cpu"

        # Build model
        if hasattr(model_module, "build_model"):
            model = model_module.build_model(config)
        elif hasattr(model_module, "Config"):
            # Try to find model class
            model_classes = [getattr(model_module, name) for name in dir(model_module)
                           if isinstance(getattr(model_module, name, None), type)
                           and issubclass(getattr(model_module, name), __import__("torch").nn.Module)]
            if model_classes:
                model = model_classes[0](config)
            else:
                return False, "No model class found"
        else:
            return False, "No build_model or model class found"

        # Forward pass
        import torch
        model.eval()
        with torch.no_grad():
            # Try to infer input shape from config
            batch_size = config.batch_size
            # Default: assume (batch, 10) for testing
            x = torch.randn(batch_size, 10)
            y = model(x)

        return True, f"Output shape: {tuple(y.shape)}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def test_overfit(module_name: str, paper_path: Path) -> Tuple[bool, str]:
    """Quick overfit-one-batch test (5 steps)."""
    try:
        sys.path.insert(0, str(paper_path.parent))

        config_spec = importlib.util.spec_from_file_location("config", paper_path / "config.py")
        config_module = importlib.util.module_from_spec(config_spec)
        config_spec.loader.exec_module(config_module)

        model_spec = importlib.util.spec_from_file_location("model", paper_path / "model.py")
        model_module = importlib.util.module_from_spec(model_spec)
        model_spec.loader.exec_module(model_module)

        config = config_module.get_config("smoke")
        config.device = "cpu"
        config.epochs = 5
        config.lr = 1e-2

        if hasattr(model_module, "build_model"):
            model = model_module.build_model(config)
        else:
            model_classes = [getattr(model_module, name) for name in dir(model_module)
                           if isinstance(getattr(model_module, name, None), type)
                           and issubclass(getattr(model_module, name), __import__("torch").nn.Module)]
            if not model_classes:
                return False, "No model class found"
            model = model_classes[0](config)

        import torch
        import torch.nn as nn

        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
        criterion = nn.CrossEntropyLoss()

        x = torch.randn(config.batch_size, 10)
        target = torch.randint(0, 10, (config.batch_size,))

        initial_loss = None
        for epoch in range(config.epochs):
            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            if epoch == 0:
                initial_loss = loss.item()

        final_loss = loss.item()
        reduction = (initial_loss - final_loss) / initial_loss if initial_loss > 0 else 0

        return True, f"Loss reduction: {reduction:.2%} (init={initial_loss:.4f}, final={final_loss:.4f})"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def run_smoke_tests(field: str = None, tier: str = "cpu", quick: bool = False) -> dict:
    """Run smoke tests for all papers."""
    modules = find_paper_modules(field)

    if not modules:
        print(f"No paper modules found in {field or 'all fields'}")
        return {"total": 0, "passed": 0, "failed": 0, "results": []}

    print(f"Found {len(modules)} paper(s) to test")
    if tier == "cpu":
        print("Running on CPU")

    results = []
    passed = 0
    failed = 0

    for i, (module_name, paper_path) in enumerate(modules, 1):
        rel_path = paper_path.relative_to(ROOT)
        print(f"\n[{i}/{len(modules)}] {rel_path}")

        # Import test
        ok, msg = test_import(module_name, paper_path)
        status = "✅" if ok else "❌"
        print(f"  Import: {status} {msg}")

        if not ok:
            failed += 1
            results.append({"paper": str(rel_path), "import": False, "forward": False, "overfit": False, "error": msg})
            continue

        # Forward test
        ok, msg = test_forward(module_name, paper_path)
        status = "✅" if ok else "❌"
        print(f"  Forward: {status} {msg}")

        if not ok:
            failed += 1
            results.append({"paper": str(rel_path), "import": True, "forward": False, "overfit": False, "error": msg})
            continue

        # Overfit test (skip in quick mode)
        if not quick:
            ok, msg = test_overfit(module_name, paper_path)
            status = "✅" if ok else "❌"
            print(f"  Overfit: {status} {msg}")

            if not ok:
                failed += 1
                results.append({"paper": str(rel_path), "import": True, "forward": True, "overfit": False, "error": msg})
                continue

            results.append({"paper": str(rel_path), "import": True, "forward": True, "overfit": True})
        else:
            results.append({"paper": str(rel_path), "import": True, "forward": True, "overfit": "skipped"})

        passed += 1

    return {"total": len(modules), "passed": passed, "failed": failed, "results": results}


def main():
    parser = argparse.ArgumentParser(description="Smoke test all paper implementations")
    parser.add_argument("--field", help="Specific field to test (e.g., 03_cnn)")
    parser.add_argument("--tier", choices=["cpu", "cuda"], default="cpu", help="Device tier")
    parser.add_argument("--quick", action="store_true", help="Skip overfit test")
    parser.add_argument("--list", action="store_true", help="List papers without testing")
    parser.add_argument("--json", action="store_true", help="Output results as JSON")
    args = parser.parse_args()

    if args.list:
        modules = find_paper_modules(args.field)
        for module_name, paper_path in modules:
            print(paper_path.relative_to(ROOT))
        return

    print("=" * 60)
    print("Paper-to-Code Smoke Test")
    print("=" * 60)

    start = time.time()
    summary = run_smoke_tests(args.field, args.tier, args.quick)
    elapsed = time.time() - start

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total:  {summary['total']}")
    print(f"Passed: {summary['passed']}")
    print(f"Failed: {summary['failed']}")
    print(f"Time:   {elapsed:.1f}s")

    if args.json:
        import json
        print("\n--- JSON ---")
        print(json.dumps(summary, indent=2))

    if summary["failed"] > 0:
        print("\nFAILED PAPERS:")
        for r in summary["results"]:
            if not r.get("import") or not r.get("forward") or r.get("overfit") is False:
                print(f"  {r['paper']}: {r.get('error', 'unknown error')}")
        sys.exit(1)
    else:
        print("\n✅ All smoke tests passed!")
        sys.exit(0)


if __name__ == "__main__":
    main()