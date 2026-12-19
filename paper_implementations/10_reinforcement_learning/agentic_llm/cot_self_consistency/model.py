"""Chain-of-Thought + Self-Consistency (Wei et al. 2022; Wang et al. 2022)."""
from __future__ import annotations
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List


def build_cot_prompt(question: str) -> str:
    return f"Question: {question.strip()}\nLet's think step by step.\nAnswer:"


def extract_answer(text: str) -> str:
    for pat in (r"Final Answer:\s*(.+)", r"Answer:\s*(.+)", r"####\s*(.+)"):
        m = re.search(pat, text, re.I)
        if m:
            return m.group(1).strip().splitlines()[0].strip().rstrip(".")
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    return nums[-1] if nums else ""


def majority_vote(answers: List[str]):
    votes = [str(a).strip().lower() for a in answers if a is not None and str(a).strip()]
    if not votes:
        return None, {}
    counts = Counter(votes)
    best = max(counts.values())
    answer = sorted(k for k, v in counts.items() if v == best)[0]
    return answer, dict(counts)


@dataclass
class MockMathLLM:
    noise_rate: float = 0.25
    calls: int = 0

    def generate(self, prompt: str, seed: int = 0) -> str:
        self.calls += 1
        m = re.search(r"(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)", prompt)
        if not m:
            return "Answer: 0"
        a, op, b = float(m.group(1)), m.group(2), float(m.group(3))
        val = {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else 0.0}[op]
        if seed % 4 == 3:
            val += 1  # noisy sample
        if float(val).is_integer():
            val = int(val)
        return f"{m.group(1)} {op} {m.group(3)} = {val}\nAnswer: {val}"


def solve_with_consistency(question: str, llm: MockMathLLM, k: int = 5) -> Dict:
    prompt = build_cot_prompt(question)
    traces = [llm.generate(prompt, seed=i) for i in range(k)]
    answers = [extract_answer(t) for t in traces]
    answer, counts = majority_vote(answers)
    return {"question": question, "answer": answer, "answers": answers,
            "counts": counts, "traces": traces, "k": k}


if __name__ == "__main__":
    res = solve_with_consistency("Compute 3 + 4", MockMathLLM(), k=5)
    print(res["answer"], res["counts"])
