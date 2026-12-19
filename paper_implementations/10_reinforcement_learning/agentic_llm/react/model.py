"""ReAct: reason + act loop with tools (Yao et al. 2022)."""
from __future__ import annotations
import ast
import operator
import re
from typing import Dict, List, Optional, Tuple

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow}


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
    if isinstance(out, float) and out.is_integer():
        return int(out)
    return round(out, 6) if isinstance(out, float) else out


class CalculatorTool:
    name = "calculator"
    def __call__(self, arg: str):
        return safe_eval(arg)


class SearchTool:
    name = "search"
    KB = {"capital of france": "Paris", "capital of japan": "Tokyo",
          "capital of italy": "Rome", "largest planet": "Jupiter"}

    def __call__(self, query: str):
        q = query.strip().lower().rstrip("?")
        if q in self.KB:
            return self.KB[q]
        for k, v in self.KB.items():
            if all(tok in k for tok in q.split()):
                return v
        return "No results found"


def parse_action(text: str) -> Tuple[Optional[str], Optional[str]]:
    m = re.search(r"Action:\s*([A-Za-z_]\w*)\s*\[(.*?)\]", text)
    return (m.group(1), m.group(2).strip()) if m else (None, None)


def parse_final_answer(text: str) -> Optional[str]:
    m = re.search(r"Final Answer:\s*(.+)", text, re.I)
    return m.group(1).strip() if m else None


class MockReActLLM:
    def next_step(self, question: str, scratchpad: str = "") -> Dict:
        q = question.lower()
        obs = [ln for ln in scratchpad.splitlines() if ln.startswith("Observation:")]
        last = obs[-1].split(":", 1)[1].strip() if obs else None
        if last is not None and last.startswith("Error:"):
            return {"thought": "Tool failed.", "action": None, "action_input": None, "final_answer": None}
        m = re.search(r"capital of ([a-z]+)", q)
        if m:
            if last is None:
                return {"thought": "Search for it.", "action": "search",
                        "action_input": f"capital of {m.group(1)}", "final_answer": None}
            return {"thought": "Got result.", "action": None, "action_input": None, "final_answer": last}
        m = re.search(r"(\d+)\s*([+\-*/])\s*(\d+)\s+multiplied by\s+(\d+)", q)
        if m:
            if last is None:
                return {"thought": "Compute first part.", "action": "calculator",
                        "action_input": f"{m.group(1)} {m.group(2)} {m.group(3)}", "final_answer": None}
            if len(obs) == 1:
                return {"thought": "Multiply result.", "action": "calculator",
                        "action_input": f"{last} * {m.group(4)}", "final_answer": None}
            return {"thought": "Done.", "action": None, "action_input": None, "final_answer": last}
        m = re.search(r"(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)", q)
        if m:
            if last is None:
                return {"thought": "Use calculator.", "action": "calculator",
                        "action_input": f"{m.group(1)} {m.group(2)} {m.group(3)}", "final_answer": None}
            return {"thought": "Got result.", "action": None, "action_input": None, "final_answer": last}
        return {"thought": "No tool needed.", "action": None, "action_input": None, "final_answer": "42"}


class ReActAgent:
    def __init__(self, llm, tools: Dict[str, callable], max_steps: int = 5):
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps

    def run(self, question: str) -> Dict:
        scratchpad = ""
        trajectory: List[Dict] = []
        for step in range(self.max_steps):
            out = self.llm.next_step(question, scratchpad)
            thought = out.get("thought", "")
            action = out.get("action")
            action_input = out.get("action_input")
            final = out.get("final_answer")
            if final is not None:
                trajectory.append({"step": step, "thought": thought, "action": None,
                                   "action_input": None, "observation": None,
                                   "final_answer": final})
                return {"answer": final, "success": True, "steps": step + 1, "trajectory": trajectory}
            if action is None or action not in self.tools:
                obs = f"Error: unknown tool {action!r}"
            else:
                try:
                    obs = str(self.tools[action](action_input))
                except Exception as e:
                    obs = f"Error: {type(e).__name__}: {e}"
            trajectory.append({"step": step, "thought": thought, "action": action,
                               "action_input": action_input, "observation": obs,
                               "final_answer": None})
            scratchpad += f"Thought: {thought}\nAction: {action}[{action_input}]\nObservation: {obs}\n"
        return {"answer": None, "success": False, "steps": self.max_steps,
                "trajectory": trajectory, "error": "max_steps exceeded"}


if __name__ == "__main__":
    tools = {"calculator": CalculatorTool(), "search": SearchTool()}
    res = ReActAgent(MockReActLLM(), tools).run("What is 3 + 4 multiplied by 5?")
    print(res["answer"])
