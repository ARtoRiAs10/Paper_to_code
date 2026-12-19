#!/usr/bin/env python3
"""
Starter evaluation harness — task metrics for agentic & reasoning papers.

This is the seed for `scripts/evaluate_all.py` described in
`next_steps/01_evaluation_plan.md`. It evaluates the agentic exercise
reference solutions on deterministic toy tasks and prints a table.

Usage:
    python next_steps/evaluation/eval_harness.py
    python next_steps/evaluation/eval_harness.py --write-json next_steps/evaluation/eval_summary.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
EX = ROOT / "next_steps" / "exercises" / "agentic"
sys.path.insert(0, str(EX))


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def evaluate_agentic() -> list[dict]:
    from mock_llm import (CalculatorTool, MockLLM, MockReActLLM, MockReflexiveLLM,
                          MockToolformerLLM, SearchTool)
    results = []

    # 01 CoT + Self-Consistency
    m = load_module("ex01", EX / "01_cot_self_consistency" / "solution.py")
    llm = MockLLM()
    questions = [("Compute 3 + 4", "7"), ("Compute 6 * 7", "42"), ("Compute 9 - 2", "7")]
    correct = sum(m.solve_with_consistency(q, llm, k=5)["answer"] == a for q, a in questions)
    results.append({"paper": "01_cot_self_consistency", "task": "toy-arithmetic",
                    "metric": "accuracy", "value": round(correct / len(questions), 3),
                    "details": f"{correct}/{len(questions)}"})

    # 02 ReAct
    m = load_module("ex02", EX / "02_react" / "solution.py")
    tools = {"calculator": CalculatorTool(), "search": SearchTool()}
    tasks = [("What is 12 * 3?", "36"), ("What is 3 + 4 multiplied by 5?", "35"),
             ("What is the capital of France?", "Paris")]
    agent = m.ReActAgent(MockReActLLM(), tools, max_steps=5)
    solved = 0
    steps = []
    for q, ans in tasks:
        res = agent.run(q)
        solved += int(res["success"] and res["answer"] == ans)
        steps.append(res["steps"])
    results.append({"paper": "02_react", "task": "toy-tools",
                    "metric": "success_rate", "value": round(solved / len(tasks), 3),
                    "details": f"{solved}/{len(tasks)}, avg_steps={sum(steps)/len(steps):.1f}"})

    # 03 Tree-of-Thoughts
    m = load_module("ex03", EX / "03_tree_of_thoughts" / "solution.py")
    res = m.beam_search((0, 0), (2, 2),
                        lambda s: m.grid_neighbors(s, 5),
                        lambda s, g: m.manhattan(s, g),
                        beam_width=2, max_depth=4)
    results.append({"paper": "03_tree_of_thoughts", "task": "toy-grid",
                    "metric": "success_rate", "value": 1.0 if res["success"] else 0.0,
                    "details": f"path_len={len(res['path'])-1}, nodes={res['nodes_expanded']}"})

    # 04 Reflexion
    m = load_module("ex04", EX / "04_reflexion" / "solution.py")
    env = m.NumberGuessEnv(secret=4, low=1, high=5)
    r_agent = m.run_reflexion(env, MockReflexiveLLM(1, 5), max_trials=4)
    base = m.run_no_reflection(m.NumberGuessEnv(4, 1, 5), MockReflexiveLLM(1, 5), max_trials=4)
    results.append({"paper": "04_reflexion", "task": "toy-number-guess",
                    "metric": "trials_to_success",
                    "value": r_agent["num_trials"] if r_agent["success"] else -1,
                    "details": f"reflexion_success={r_agent['success']}, baseline_success={base['success']}"})

    # 05 Toolformer
    m = load_module("ex05", EX / "05_toolformer" / "solution.py")
    tools = {"calculator": CalculatorTool(), "search": SearchTool()}
    examples = [
        ("The result of 6*7 is unknown.", "42"),
        ("The capital of France is unknown.", "Paris"),
    ]
    kept_helpful = 0
    total_kept = 0
    for text, target in examples:
        r = m.annotate_example(MockToolformerLLM(), text, target, tools, threshold=0.5)
        total_kept += len(r["kept_calls"])
        kept_helpful += int(target in r["annotated"])
    results.append({"paper": "05_toolformer", "task": "toy-annotation",
                    "metric": "helpful_call_rate",
                    "value": round(kept_helpful / max(total_kept, 1), 3),
                    "details": f"helpful={kept_helpful}, kept={total_kept}"})

    # 06 RAG
    m = load_module("ex06", EX / "06_rag" / "solution.py")
    docs = [
        "The capital of France is Paris.",
        "The capital of Japan is Tokyo.",
        "Water boils at 100 degrees Celsius.",
        "The speed of light is 299792458 m/s.",
        "The largest planet is Jupiter.",
    ]
    retriever = m.SimpleRetriever(docs)
    qs = [("What is the capital of France?", 0), ("What is the capital of Japan?", 1),
          ("What is the largest planet?", 4), ("What is the speed of light?", 3)]
    hits = sum(gold in [i for i, _ in retriever.retrieve(q, k=2)] for q, gold in qs)
    results.append({"paper": "06_rag", "task": "toy-retrieval",
                    "metric": "hit_rate@2", "value": round(hits / len(qs), 3),
                    "details": f"{hits}/{len(qs)}"})

    # 07 DPO
    m = load_module("ex07", EX / "07_dpo" / "solution.py")
    res = m.toy_dpo_training(steps=50, beta=1.0, lr=0.1)
    results.append({"paper": "07_dpo", "task": "toy-preference",
                    "metric": "reward_margin", "value": round(res["final_margin"], 3),
                    "details": f"initial={res['initial_margin']:.3f}"})

    # 08 GRPO
    m = load_module("ex08", EX / "08_grpo" / "solution.py")
    rewards = torch.tensor([[1.0, 0.0, 0.0, 1.0], [2.0, 1.0, 0.0, 1.0]])
    adv = m.compute_group_advantages(rewards)
    mean_ok = bool(torch.allclose(adv.mean(-1), torch.zeros(2), atol=1e-5))
    std_ok = bool(torch.allclose(adv.std(-1, unbiased=True), torch.ones(2), atol=1e-4))
    results.append({"paper": "08_grpo", "task": "toy-advantage-normalisation",
                    "metric": "normalised", "value": 1.0 if (mean_ok and std_ok) else 0.0,
                    "details": f"mean0={mean_ok}, std1={std_ok}"})

    # DeepSeekMath GRPO end-to-end (from main repo)
    dsm_path = ROOT / "paper_implementations" / "05_transformers_llm" / "deepseekmath" / "deepseekmath.py"
    if dsm_path.exists():
        dsm = load_module("dsm", dsm_path)
        torch.manual_seed(0)
        policy = dsm.TinyCausalLM(vocab_size=8, d_model=32, n_layers=1, n_heads=2, max_seq_len=8)
        trainer = dsm.GRPOTrainer(
            policy, reward_fn=dsm.ToyArithmeticReward(8),
            config=dsm.GRPOConfig(group_size=4, lr=3e-3, kl_coef=0.0),
            prompt_len=1, completion_len=2, vocab_size=8,
        )
        prompts = torch.tensor([[3], [5]])
        first = trainer.step(prompts)
        for _ in range(39):
            last = trainer.step(prompts)
        results.append({"paper": "05_transformers_llm/deepseekmath",
                        "task": "toy-arithmetic-rl",
                        "metric": "final_reward", "value": round(last.reward_mean, 3),
                        "details": f"initial={first.reward_mean:.3f}"})
    return results


def render_markdown(results: list[dict]) -> str:
    lines = [
        "# Agentic & Reasoning Evaluation (starter)",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "| Paper | Task | Metric | Value | Details |",
        "|-------|------|--------|-------|---------|",
    ]
    for r in results:
        lines.append(f"| {r['paper']} | {r['task']} | {r['metric']} | {r['value']} | {r['details']} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-json", default=None)
    ap.add_argument("--write-md", default=None)
    args = ap.parse_args()
    t0 = time.time()
    results = evaluate_agentic()
    print(render_markdown(results))
    print(f"Elapsed: {time.time() - t0:.2f}s")
    if args.write_json:
        Path(args.write_json).write_text(json.dumps(
            {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "results": results}, indent=2))
        print("Wrote", args.write_json)
    if args.write_md:
        Path(args.write_md).write_text(render_markdown(results))
        print("Wrote", args.write_md)


if __name__ == "__main__":
    main()
