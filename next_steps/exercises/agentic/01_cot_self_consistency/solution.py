"""Reference solution — 01 Chain-of-Thought + Self-Consistency."""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List


def build_cot_prompt(question: str) -> str:
    """Append a chain-of-thought elicitation cue to a question."""
    return f"Question: {question.strip()}\nLet's think step by step.\nAnswer:"


def extract_answer(text: str) -> str:
    """Extract the final answer from a reasoning trace.

    Priority: 'Answer: X' / 'Final Answer: X' -> '#### X' -> last number.
    """
    for pat in (r"Final Answer:\s*(.+)", r"Answer:\s*(.+)", r"####\s*(.+)"):
        m = re.search(pat, text, re.I)
        if m:
            return m.group(1).strip().splitlines()[0].strip().rstrip(".")
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    return nums[-1] if nums else ""


def majority_vote(answers: List[str]):
    """Return (answer, counts) where answer is the most frequent string.

    Ties are broken deterministically by sorted value (lexicographic).
    """
    votes = [a for a in answers if a is not None and str(a).strip() != ""]
    if not votes:
        return None, {}
    normalized = [str(a).strip().lower() for a in votes]
    counts = Counter(normalized)
    best_count = max(counts.values())
    tied = sorted(k for k, v in counts.items() if v == best_count)
    return tied[0], dict(counts)


def solve_with_consistency(question: str, llm, k: int = 5) -> Dict:
    """Sample k CoT traces, extract answers, take majority vote."""
    prompt = build_cot_prompt(question)
    traces = []
    answers = []
    for seed in range(k):
        trace = llm.generate(prompt, seed=seed, temperature=1.0)
        traces.append(trace)
        answers.append(extract_answer(trace))
    answer, counts = majority_vote(answers)
    return {
        "question": question,
        "answer": answer,
        "answers": answers,
        "counts": counts,
        "traces": traces,
        "k": k,
    }
