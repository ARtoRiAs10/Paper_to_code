import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from environment import GridWorld
from q_learning import QLearning


def test_gridworld_reset_and_steps():
    env = GridWorld(size=3)
    s = env.reset()
    assert s == (0, 0)
    s, r, done = env.step(1)  # down
    assert s == (1, 0) and r == 0 and done is False
    s, r, done = env.step(3)  # right
    assert s == (1, 1) and r == 0
    s, r, done = env.step(1)
    s, r, done = env.step(3)
    assert s == (2, 2) and r == 1 and done is True


def test_qlearning_update_rule_and_action_bounds():
    env = GridWorld(size=3)
    ql = QLearning(env, alpha=0.5, gamma=0.9, epsilon=0.0)
    assert ql.q_table.shape == (3, 3, 4)
    ql.update((0, 0), 3, reward=1.0, next_state=(0, 1))
    expected = 0.5 * (1.0 + 0.9 * 0.0 - 0.0)
    assert abs(ql.q_table[0, 0, 3] - expected) < 1e-9
    for _ in range(10):
        a = ql.choose_action((0, 0))
        assert a in (0, 1, 2, 3)


def test_qlearning_exploit_picks_max_action():
    env = GridWorld(size=3)
    ql = QLearning(env, epsilon=0.0)
    ql.q_table[1, 1, 2] = 5.0
    assert ql.choose_action((1, 1)) == 2
