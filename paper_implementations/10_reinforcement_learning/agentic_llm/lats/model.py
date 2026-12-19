"""LATS: LLM agent + Monte-Carlo tree search (Zhou et al. 2023)."""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class LATSNode:
    state: int
    parent: Optional["LATSNode"] = None
    action: Optional[int] = None
    children: List["LATSNode"] = field(default_factory=list)
    visits: int = 0
    value: float = 0.0
    untried_actions: List[int] = field(default_factory=list)


def uct_score(parent_visits: int, child_value: float, child_visits: int,
              c: float = 1.4) -> float:
    if child_visits == 0:
        return float("inf")
    exploitation = child_value / child_visits
    exploration = c * math.sqrt(math.log(max(parent_visits, 1)) / child_visits)
    return exploitation + exploration


class MockLATSLlm:
    """Toy line-world: states 0..max_state; goal is target."""
    def __init__(self, max_state: int = 6):
        self.max_state = max_state

    def propose_actions(self, state: int) -> List[int]:
        actions = []
        if state + 1 <= self.max_state:
            actions.append(1)
        if state - 1 >= 0:
            actions.append(-1)
        return actions

    def step(self, state: int, action: int) -> int:
        return max(0, min(self.max_state, state + action))

    def evaluate(self, state: int, goal: int) -> float:
        if state == goal:
            return 1.0
        return 0.5 * max(0.0, 1.0 - abs(state - goal) / max(self.max_state, 1))


def lats_search(llm, start: int, goal: int, num_iterations: int = 40,
                c: float = 1.4) -> dict:
    root = LATSNode(state=start, untried_actions=llm.propose_actions(start))
    nodes_expanded = 0
    goal_node: Optional[LATSNode] = None
    for _ in range(num_iterations):
        # 1. selection: descend by UCT while node is fully expanded (stop at goal)
        node = root
        while not node.untried_actions and node.children and node.state != goal:
            node = max(node.children,
                       key=lambda ch: uct_score(node.visits, ch.value, ch.visits, c))
        # 2. expansion (terminal goal states are not expanded)
        if node.state != goal and node.untried_actions:
            action = node.untried_actions.pop(0)
            child_state = llm.step(node.state, action)
            child = LATSNode(state=child_state, parent=node, action=action,
                             untried_actions=llm.propose_actions(child_state))
            node.children.append(child)
            node = child
            nodes_expanded += 1
        # 3. evaluation
        value = llm.evaluate(node.state, goal)
        # 4. backpropagation
        cur = node
        while cur is not None:
            cur.visits += 1
            cur.value += value
            if cur.state == goal:
                goal_node = cur
            cur = cur.parent
    # extract best path: path to goal if found, otherwise most-visited path
    if goal_node is not None:
        node = goal_node
    else:
        node = root
        while node.children:
            node = max(node.children, key=lambda ch: (ch.visits, ch.value))
    final_state = node.state
    actions: List[int] = []
    states: List[int] = [node.state]
    while node.parent is not None:
        actions.append(node.action)
        node = node.parent
        states.append(node.state)
    actions.reverse()
    states.reverse()
    return {
        "success": final_state == goal,
        "final_state": final_state,
        "actions": actions,
        "states": states,
        "nodes_expanded": nodes_expanded,
        "root_visits": root.visits,
    }


if __name__ == "__main__":
    llm = MockLATSLlm(max_state=6)
    res = lats_search(llm, start=1, goal=5, num_iterations=40)
    print(res)
