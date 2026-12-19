#!/usr/bin/env python3
"""
Run all agentic exercises.

Usage:
    python run_all.py                 # run reference solution tests
    python run_all.py --check-student # run tests against your exercise.py (TODO stubs)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).parent
EXERCISES = sorted(
    d for d in BASE.iterdir()
    if d.is_dir() and any(d.glob("test_exercise.py"))
)


def run_one(folder: Path, impl: str, verbose: bool = False) -> tuple[int, str]:
    env = dict(os.environ)
    env["EXERCISE_IMPL"] = impl
    env["PYTHONPATH"] = str(folder) + os.pathsep + str(BASE) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [sys.executable, "-m", "pytest", "test_exercise.py", "-q", "--tb=line"]
    if verbose:
        cmd.append("-v")
    proc = subprocess.run(cmd, cwd=str(folder), env=env, capture_output=True, text=True)
    out = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, out.strip().splitlines()[-1] if out.strip() else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-student", action="store_true",
                    help="run tests against exercise.py instead of solution.py")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    impl = "exercise" if args.check_student else "solution"

    print(f"Running {len(EXERCISES)} agentic exercises with impl={impl}\n")
    passed = 0
    for folder in EXERCISES:
        code, last = run_one(folder, impl, verbose=args.verbose)
        status = "PASS" if code == 0 else "FAIL"
        if code == 0:
            passed += 1
        print(f"[{status}] {folder.name:<28} {last}")
    print(f"\n{passed}/{len(EXERCISES)} exercises passed")
    if not args.check_student and passed != len(EXERCISES):
        sys.exit(1)
    if args.check_student and passed == 0:
        print("No student implementations completed yet — try an exercise.py!")


if __name__ == "__main__":
    main()
