"""
Shared deterministic mock LLM + tools for the agentic exercises.

No API keys, no network, no post-2024 model needed: every exercise drives these
deterministic stand-ins so you can focus on the *algorithm* (CoT, ReAct, ToT,
Reflexion, Toolformer, RAG, DPO, GRPO) instead of model access.
"""
from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional


# ============================================================
# Safe calculator tool (AST based, no eval)
# ============================================================

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_eval(expr: str):
    """Evaluate a basic arithmetic expression safely."""
    expr = expr.strip()
    # allow "sqrt(16)" style calls
    expr = re.sub(r"sqrt\(([^()]*)\)", r"((\1) ** 0.5)", expr)
    tree = ast.parse(expr, mode="eval")

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError("only numeric constants allowed")
        if isinstance(node, ast.BinOp):
            return _BIN_OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp):
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"unsupported expression: {expr}")

    result = _eval(tree)
    if isinstance(result, float) and result.is_integer():
        return int(result)
    if isinstance(result, float):
        return round(result, 6)
    return result


class CalculatorTool:
    """Tool callable: ``calculator[2 + 2]`` -> ``4``."""

    name = "calculator"

    def __call__(self, arg: str):
        if not arg or not arg.strip():
            raise ValueError("empty calculator input")
        return safe_eval(arg)


class SearchTool:
    """Mock web search backed by a tiny dictionary."""

    name = "search"

    DEFAULT_KB = {
        "capital of france": "Paris",
        "capital of japan": "Tokyo",
        "capital of italy": "Rome",
        "capital of germany": "Berlin",
        "height of mount everest": "8849 metres",
        "speed of light": "299792458 m/s",
        "largest planet": "Jupiter",
        "boiling point of water": "100 degrees Celsius",
    }

    def __init__(self, kb: Optional[Dict[str, str]] = None):
        self.kb = {k.lower(): v for k, v in (kb or self.DEFAULT_KB).items()}

    def __call__(self, query: str):
        q = query.strip().lower().rstrip("?")
        if q in self.kb:
            return self.kb[q]
        # loose keyword match
        for key, value in self.kb.items():
            if all(tok in key for tok in q.split()):
                return value
        return "No results found"


# ============================================================
# Mock LLM
# ============================================================

@dataclass
class MockLLM:
    """
    Deterministic mock language model.

    It understands a handful of toy patterns (arithmetic, capitals, counting)
    and is intentionally noisy when ``seed`` varies so algorithms like
    self-consistency / reflexion have something to correct.
    """

    name: str = "mock-llm"
    noise_rate: float = 0.25
    call_count: int = 0
    history: List[str] = field(default_factory=list)

    # ---- generic generate ----
    def generate(self, prompt: str, seed: int = 0, temperature: float = 0.0) -> str:
        self.call_count += 1
        self.history.append(prompt)
        p = prompt.lower()

        # arithmetic expression in prompt
        m = re.search(r"(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)", p)
        if m:
            a, op, b = float(m.group(1)), m.group(2), float(m.group(3))
            val = {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else 0}[op]
            if temperature > 0 and (seed % 4 == 3):
                val += 1  # noisy sample
            if float(val).is_integer():
                val = int(val)
            if "step by step" in p or "let's think" in p:
                return f"{m.group(1)} {op} {m.group(3)} = {val}\nAnswer: {val}"
            return f"Answer: {val}"

        # capital lookup from prompt text
        mc = re.search(r"capital of ([a-z]+)", p)
        if mc:
            ans = SearchTool().kb.get(f"capital of {mc.group(1)}", "Unknown")
            if temperature > 0 and seed % 5 == 4:
                ans = "Unknown"
            return f"The capital of {mc.group(1).title()} is {ans}.\nFinal Answer: {ans}"

        # counting / next-token style fallback
        if "final answer" in p or "answer:" in p:
            return "Final Answer: 0"
        return "I think the answer is 42.\nFinal Answer: 42"

    # ---- simple math reasoning with noise for self-consistency ----
    def solve_math(self, question: str, seed: int = 0) -> str:
        return self.generate(question + "\nLet's think step by step.", seed=seed, temperature=1.0)


__all__ = [
    "safe_eval",
    "CalculatorTool",
    "SearchTool",
    "MockLLM",
]


# ============================================================
# Exercise-specific deterministic mock agents
# ============================================================

class MockReActLLM:
    """Scripted ReAct policy: returns Thought / Action / Final Answer dicts."""

    def __init__(self):
        self._calc = CalculatorTool()
        self._search = SearchTool()

    def next_step(self, question: str, scratchpad: str = "") -> Dict[str, Optional[str]]:
        q = question.lower()
        obs_lines = [ln for ln in scratchpad.splitlines() if ln.startswith("Observation:")]
        last_obs = obs_lines[-1].split(":", 1)[1].strip() if obs_lines else None
        if last_obs is not None and last_obs.startswith("Error:"):
            # tool failed: do not pretend we have an answer
            return {"thought": "The tool call failed.", "action": None,
                    "action_input": None, "final_answer": None}

        # search-style question
        m = re.search(r"capital of ([a-z]+)", q)
        if m:
            if last_obs is None:
                return {"thought": f"I should search for the capital of {m.group(1)}.",
                        "action": "search", "action_input": f"capital of {m.group(1)}",
                        "final_answer": None}
            return {"thought": "I have the search result.", "action": None,
                    "action_input": None, "final_answer": last_obs}

        # multi-step arithmetic: "What is a + b multiplied by c?"
        m = re.search(r"(\d+)\s*([+\-*/])\s*(\d+)\s+multiplied by\s+(\d+)", q)
        if m:
            a, op, b, c = m.group(1), m.group(2), m.group(3), m.group(4)
            if last_obs is None:
                return {"thought": "First compute the sum.", "action": "calculator",
                        "action_input": f"{a} {op} {b}", "final_answer": None}
            if len(obs_lines) == 1:
                return {"thought": "Now multiply the result.", "action": "calculator",
                        "action_input": f"{last_obs} * {c}", "final_answer": None}
            return {"thought": "All steps done.", "action": None,
                    "action_input": None, "final_answer": last_obs}

        # single arithmetic: "What is a op b?"
        m = re.search(r"(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)", q)
        if m:
            if last_obs is None:
                return {"thought": "I can use the calculator.", "action": "calculator",
                        "action_input": f"{m.group(1)} {m.group(2)} {m.group(3)}",
                        "final_answer": None}
            return {"thought": "The calculator gave a result.", "action": None,
                    "action_input": None, "final_answer": last_obs}

        return {"thought": "No tool needed.", "action": None, "action_input": None,
                "final_answer": "42"}


class MockReflexiveLLM:
    """Agent that starts by guessing low and uses reflections to narrow a range."""

    def __init__(self, low: int = 1, high: int = 5):
        self.low = low
        self.high = high
        self.last_guess: Optional[int] = None

    def act(self, reflections: List[str]) -> str:
        """Produce next guess given accumulated verbal reflections."""
        if reflections:
            last = reflections[-1].lower()
            if self.last_guess is not None:
                if "higher" in last or "too low" in last:
                    self.low = max(self.low, self.last_guess + 1)
                elif "lower" in last or "too high" in last:
                    self.high = min(self.high, self.last_guess - 1)
        if not reflections:
            guess = self.low
        else:
            guess = (self.low + self.high) // 2
        self.last_guess = guess
        return str(guess)

    def reflect(self, guess: str, feedback: str, success: bool) -> str:
        """Convert environment feedback into a verbal reflection."""
        if success:
            return f"Guess {guess} was correct."
        fb = feedback.lower()
        if "low" in fb:
            return f"The guess {guess} was too low. I should try higher."
        if "high" in fb:
            return f"The guess {guess} was too high. I should try lower."
        return f"The guess {guess} was wrong: {feedback}"


class MockToolformerLLM:
    """Proposes candidate API calls inside a text span."""

    def propose_api_calls(self, text: str) -> List[Dict]:
        candidates = []
        # arithmetic patterns like 6*7 or sqrt(16)
        for m in re.finditer(r"(\d+(?:\s*[+\-*/]\s*\d+)+)", text):
            candidates.append({
                "position": m.start(),
                "length": len(m.group(0)),
                "tool": "calculator",
                "arg": m.group(0),
            })
        for m in re.finditer(r"capital of ([a-z]+)", text, re.I):
            candidates.append({
                "position": m.start(),
                "length": len(m.group(0)),
                "tool": "search",
                "arg": m.group(0).lower(),
            })
        return candidates
