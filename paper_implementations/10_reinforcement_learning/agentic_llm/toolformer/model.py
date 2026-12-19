"""Toolformer (Schick et al. 2023) — self-supervised tool-call annotation."""
from __future__ import annotations
import ast
import operator
import re
from typing import Dict, List

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv}


def safe_eval(expr: str):
    tree = ast.parse(expr.strip(), mode="eval")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.BinOp):
            return _BIN[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp):
            return (-ev(node.operand)) if isinstance(node.op, ast.USub) else ev(node.operand)
        raise ValueError("unsupported expression")

    out = ev(tree)
    return int(out) if isinstance(out, float) and out.is_integer() else out


class CalculatorTool:
    name = "calculator"
    def __call__(self, arg: str):
        return safe_eval(arg)


class SearchTool:
    name = "search"
    KB = {"capital of france": "Paris", "capital of japan": "Tokyo",
          "largest planet": "Jupiter"}
    def __call__(self, query: str):
        q = query.strip().lower().rstrip("?")
        if q in self.KB:
            return self.KB[q]
        for k, v in self.KB.items():
            if all(tok in k for tok in q.split()):
                return v
        return "No results found"


class MockToolformerLLM:
    def propose_api_calls(self, text: str) -> List[Dict]:
        cands = []
        for m in re.finditer(r"(\d+(?:\s*[+\-*/]\s*\d+)+)", text):
            cands.append({"position": m.start(), "length": len(m.group(0)),
                          "tool": "calculator", "arg": m.group(0)})
        for m in re.finditer(r"capital of ([a-z]+)", text, re.I):
            cands.append({"position": m.start(), "length": len(m.group(0)),
                          "tool": "search", "arg": m.group(0).lower()})
        return cands


def compute_loss(text: str, target: str) -> float:
    return 0.0 if str(target) in text else 1.0


def annotate_example(llm, text: str, target: str, tools: Dict, threshold: float = 0.5) -> Dict:
    loss_before = compute_loss(text, target)
    current = text
    loss = loss_before
    kept = []
    candidates = sorted(llm.propose_api_calls(text), key=lambda c: -c["position"])
    for cand in candidates:
        fn = tools.get(cand["tool"])
        if fn is None:
            continue
        try:
            result = str(fn(cand["arg"]))
        except Exception:
            continue
        end = cand["position"] + cand["length"]
        insertion = f" [{cand['tool']}({cand['arg']}) -> {result}]"
        candidate_text = current[:end] + insertion + current[end:]
        new_loss = compute_loss(candidate_text, target)
        if loss - new_loss >= threshold:
            kept.append({"position": cand["position"], "length": cand["length"],
                         "tool": cand["tool"], "arg": cand["arg"], "result": result})
            current = candidate_text
            loss = new_loss
    kept.sort(key=lambda c: c["position"])
    return {"annotated": current, "kept_calls": kept,
            "loss_before": loss_before, "loss_after": loss}


if __name__ == "__main__":
    tools = {"calculator": CalculatorTool(), "search": SearchTool()}
    res = annotate_example(MockToolformerLLM(), "The result of 6*7 is unknown.", "42", tools)
    print(res)
