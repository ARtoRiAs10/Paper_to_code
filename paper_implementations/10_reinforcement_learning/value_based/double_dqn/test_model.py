import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import QNetwork, DoubleDQNAgent, double_dqn_target, dqn_loss, build_model


def test_double_target_manual_formula():
    torch.manual_seed(0)
    online = QNetwork(4, 3, 16)
    target = QNetwork(4, 3, 16)
    next_obs = torch.randn(2, 4)
    rewards = torch.tensor([1.0, 0.0])
    dones = torch.tensor([0.0, 1.0])
    gamma = 0.9
    with torch.no_grad():
        a_star = online(next_obs).argmax(-1, keepdim=True)
        q_next = target(next_obs).gather(1, a_star).squeeze(1)
        expected = rewards + gamma * (1 - dones) * q_next
    got = double_dqn_target(online, target, next_obs, rewards, dones, gamma)
    assert torch.allclose(got, expected, atol=1e-6)


def test_double_differs_from_vanilla_when_nets_differ():
    torch.manual_seed(0)
    online = QNetwork(4, 3, 16)
    target = QNetwork(4, 3, 16)
    next_obs = torch.randn(2, 4)
    rewards = torch.zeros(2); dones = torch.zeros(2)
    double_y = double_dqn_target(online, target, next_obs, rewards, dones, gamma=0.9)
    with torch.no_grad():
        vanilla = 0.9 * target(next_obs).max(dim=-1).values
    assert not torch.allclose(double_y, vanilla)


def test_loss_and_gradients():
    torch.manual_seed(0)
    agent = DoubleDQNAgent(4, 2, 16)
    obs = torch.randn(4, 4); next_obs = torch.randn(4, 4)
    actions = torch.randint(0, 2, (4,))
    loss = dqn_loss(agent.online, agent.target, obs, actions,
                    torch.randn(4), next_obs, torch.zeros(4))
    loss.backward()
    assert agent.online.net[0].weight.grad is not None


def test_agent_train_step_and_target_sync():
    torch.manual_seed(0)
    agent = DoubleDQNAgent(4, 2, 16)
    obs = torch.randn(4, 4)
    loss = agent.train_step(obs, torch.randint(0, 2, (4,)), torch.randn(4),
                            torch.randn(4, 4), torch.zeros(4))
    assert loss > 0
    agent.sync_target()
    for p, q in zip(agent.online.parameters(), agent.target.parameters()):
        assert torch.allclose(p, q)


def test_select_action():
    torch.manual_seed(0)
    agent = DoubleDQNAgent(4, 3, 16)
    a = agent.select_action(torch.randn(4), epsilon=0.0)
    assert a in (0, 1, 2)


def test_build_model_shape():
    m = build_model(get_config("smoke"))
    assert m(torch.randn(2, 4)).shape == (2, 2)
