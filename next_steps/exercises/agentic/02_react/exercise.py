"""YOUR TASK — 02 ReAct (Reason + Act).

Implement the parser and the ReAct loop. Read the README for hints.
Run: EXERCISE_IMPL=exercise pytest test_exercise.py -v
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple


def parse_action(text: str) -> Tuple[Optional[str], Optional[str]]:
    """Parse ``Action: tool[arg]`` into (tool, arg); return (None, None) if absent."""
    raise NotImplementedError("TODO: parse the Action line")


def parse_final_answer(text: str) -> Optional[str]:
    """Parse ``Final Answer: ...``; return None if absent."""
    raise NotImplementedError("TODO: parse the Final Answer line")


class ReActAgent:
    def __init__(self, llm, tools: Dict[str, callable], max_steps: int = 5):
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps

    def run(self, question: str) -> Dict:
        """Run Thought/Action/Observation loop until Final Answer.

        Return {'answer', 'success', 'steps', 'trajectory'}.
        Trajectory entries: {'step','thought','action','action_input',
                             'observation','final_answer'}.
        """
        raise NotImplementedError("TODO: implement the ReAct loop")
