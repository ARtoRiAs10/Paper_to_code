import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from DQN import DQN, ReplayBuffer


def test_dqn_forward_shape():
    m = DQN(num_actions=4)
    x = torch.randn(2, 4, 84, 84)
    out = m(x)
    assert out.shape == (2, 4)


def test_dqn_gradients_flow():
    m = DQN(num_actions=3)
    m(torch.randn(1, 4, 84, 84)).sum().backward()
    assert m.conv1.weight.grad is not None
    assert m.fc2.weight.grad is not None


def test_replay_buffer_push_len_and_sample():
    buf = ReplayBuffer(capacity=10)
    state = np.zeros((4, 84, 84), dtype=np.float32)
    for i in range(5):
        buf.push(state, i % 2, float(i), state, False)
    assert len(buf) == 5
    states, actions, rewards, next_states, dones = buf.sample(3)
    assert states.shape[0] == 3
    assert len(actions) == 3 and len(rewards) == 3
    assert len(dones) == 3
