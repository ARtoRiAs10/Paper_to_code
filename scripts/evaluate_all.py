#!/usr/bin/env python3
"""
Unified evaluation report across the repository.

Combines:
  1. Agentic / reasoning todo-task metrics (from next_steps/evaluation/eval_harness.py)
  2. Paper inventory: status, tests count, README, benchmark availability

Writes:
  - benchmarks/results/eval_summary.json
  - docs/EVALUATION.md

Usage:
    python scripts/evaluate_all.py
    python scripts/evaluate_all.py --write-md docs/EVALUATION.md
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).parent.parent
PAPER_DIR = ROOT / "paper_implementations"
BENCH_JSON = ROOT / "benchmarks" / "results" / "summary.json"
EVAL_JSON = ROOT / "benchmarks" / "results" / "eval_summary.json"


def count_tests(paper_dir: Path) -> int:
    count = 0
    for f in paper_dir.glob("test_*.py"):
        try:
            tree = ast.parse(f.read_text(encoding="utf-8", errors="replace"))
            count += sum(1 for node in ast.walk(tree)
                         if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                         and node.name.startswith("test_"))
        except SyntaxError:
            pass
    return count


def inventory() -> list[dict]:
    bench = {}
    if BENCH_JSON.exists():
        try:
            for r in json.loads(BENCH_JSON.read_text()).get("results", []):
                bench[r["paper"]] = r.get("status")
        except Exception:
            pass
    rows = []
    for yml in sorted(PAPER_DIR.rglob("paper.yaml")):
        if "__pycache__" in str(yml) or "_template" in str(yml):
            continue
        d = yml.parent
        meta = yaml.safe_load(yml.read_text()) or {}
        paper = meta.get("paper", {})
        impl = meta.get("implementation", {})
        rel = str(d.relative_to(PAPER_DIR))
        rows.append({
            "paper": rel,
            "field": rel.split("/")[0],
            "title": paper.get("title", rel),
            "year": paper.get("year"),
            "status": impl.get("status", "planned"),
            "framework": impl.get("framework", ""),
            "tests": count_tests(d),
            "has_readme": (d / "README.md").exists() or (d / "readme.md").exists(),
            "benchmark_status": bench.get(rel, "not-run"),
        })
    return rows


def agentic_metrics() -> list[dict]:
    harness = ROOT / "next_steps" / "evaluation" / "eval_harness.py"
    if not harness.exists():
        return []
    spec = importlib.util.spec_from_file_location("eval_harness", harness)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eval_harness"] = mod
    spec.loader.exec_module(mod)
    return mod.evaluate_agentic()


def render_markdown(agentic: list[dict], rows: list[dict]) -> str:
    total = len(rows)
    complete = sum(1 for r in rows if r["status"] == "complete")
    with_tests = sum(1 for r in rows if r["tests"] > 0)
    with_readme = sum(1 for r in rows if r["has_readme"])
    benchmarked = sum(1 for r in rows if r["benchmark_status"] == "ok")
    total_tests = sum(r["tests"] for r in rows)

    lines = [
        "# Evaluation Report",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Repository inventory",
        "",
        f"- Papers with `paper.yaml`: **{total}**",
        f"- Status complete: **{complete}/{total}**",
        f"- With per-paper tests: **{with_tests}/{total}** ({total_tests} test functions)",
        f"- With README: **{with_readme}/{total}**",
        f"- Benchmarked (built torch models): **{benchmarked}/{total}**",
        "",
        "## Agentic & reasoning task metrics",
        "",
        "| Paper | Task | Metric | Value | Details |",
        "|-------|------|--------|-------|---------|",
    ]
    for r in agentic:
        lines.append(f"| {r['paper']} | {r['task']} | {r['metric']} | {r['value']} | {r['details']} |")

    lines += ["", "## Paper inventory", "",
              "| Paper | Status | Tests | README | Benchmark |",
              "|-------|--------|-------|--------|-----------|"]
    for r in rows:
        lines.append(f"| {r['paper']} | {r['status']} | {r['tests']} | "
                     f"{'yes' if r['has_readme'] else 'no'} | {r['benchmark_status']} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-json", default=str(EVAL_JSON))
    ap.add_argument("--write-md", default=str(ROOT / "docs" / "EVALUATION.md"))
    args = ap.parse_args()

    t0 = time.time()
    agentic = agentic_metrics()
    rows = inventory()
    md = render_markdown(agentic, rows)
    print(md[:1500])
    out_json = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "inventory": rows,
        "agentic": agentic,
        "summary": {
            "papers": len(rows),
            "complete": sum(1 for r in rows if r["status"] == "complete"),
            "with_tests": sum(1 for r in rows if r["tests"] > 0),
            "with_readme": sum(1 for r in rows if r["has_readme"]),
            "benchmarked": sum(1 for r in rows if r["benchmark_status"] == "ok"),
        },
    }
    Path(args.write_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.write_json).write_text(json.dumps(out_json, indent=2))
    Path(args.write_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.write_md).write_text(md)
    print(f"Wrote {args.write_json} and {args.write_md} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
