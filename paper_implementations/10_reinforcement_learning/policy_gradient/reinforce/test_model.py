import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from REINFORCE import PolicyNetwork, calculate_discounted_rewards


def test_policy_network_probs():
    torch.manual_seed(0)
    net = PolicyNetwork().eval()
    x = torch.randn(4, 4)
    probs = net(x)
    assert probs.shape == (4, 2)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(4), atol=1e-5)
    assert (probs >= 0).all()


def test_discounted_rewards_formula():
    rewards = [1.0, 1.0, 1.0]
    discounted = calculate_discounted_rewards(rewards, gamma=0.5)
    assert torch.allclose(discounted, torch.tensor([1.75, 1.5, 1.0]))


def test_discounted_rewards_empty_and_single():
    assert calculate_discounted_rewards([]).numel() == 0
    assert torch.allclose(calculate_discounted_rewards([2.0]), torch.tensor([2.0]))


def test_policy_gradients_flow():
    torch.manual_seed(0)
    net = PolicyNetwork()
    probs = net(torch.randn(3, 4))
    loss = -torch.log(probs[:, 0] + 1e-8).mean()
    loss.backward()
    assert net.fc1.weight.grad is not None
    assert not torch.isnan(net.fc1.weight.grad).any()
