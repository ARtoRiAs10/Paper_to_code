"""Reference solution — 02 ReAct (Reason + Act)."""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple


def parse_action(text: str) -> Tuple[Optional[str], Optional[str]]:
    """Parse ``Action: tool[arg]`` -> (tool, arg); else (None, None)."""
    m = re.search(r"Action:\s*([A-Za-z_]\w*)\s*\[(.*?)\]", text)
    if not m:
        return None, None
    return m.group(1), m.group(2).strip()


def parse_final_answer(text: str) -> Optional[str]:
    """Parse ``Final Answer: ...`` -> string; else None."""
    m = re.search(r"Final Answer:\s*(.+)", text, re.I)
    return m.group(1).strip() if m else None


class ReActAgent:
    """Interleaves Thought -> Action -> Observation until a Final Answer."""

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
            final_answer = out.get("final_answer")

            if final_answer is not None:
                trajectory.append({
                    "step": step, "thought": thought, "action": None,
                    "action_input": None, "observation": None,
                    "final_answer": final_answer,
                })
                return {"answer": final_answer, "success": True,
                        "steps": step + 1, "trajectory": trajectory}

            if action is None or action not in self.tools:
                obs = f"Error: unknown tool {action!r}"
            else:
                try:
                    obs = str(self.tools[action](action_input))
                except Exception as e:  # noqa: BLE001
                    obs = f"Error: {type(e).__name__}: {e}"

            trajectory.append({
                "step": step, "thought": thought, "action": action,
                "action_input": action_input, "observation": obs,
                "final_answer": None,
            })
            scratchpad += (
                f"Thought: {thought}\n"
                f"Action: {action}[{action_input}]\n"
                f"Observation: {obs}\n"
            )

        return {"answer": None, "success": False, "steps": self.max_steps,
                "trajectory": trajectory, "error": "max_steps exceeded"}
