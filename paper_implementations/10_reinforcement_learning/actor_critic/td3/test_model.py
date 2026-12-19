import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from model import (Actor, Critic, target_q, smooth_target_action,
                   critic_loss, soft_update, TD3Agent)


def test_actor_critic_shapes():
    actor = Actor(4, 2); critic = Critic(4, 2)
    obs = torch.randn(3, 4)
    act = actor(obs)
    assert act.shape == (3, 2)
    assert act.min() >= -1 and act.max() <= 1
    q1, q2 = critic(obs, act)
    assert q1.shape == (3, 1) and q2.shape == (3, 1)


def test_target_q_uses_min_of_twins():
    r = torch.tensor([[1.0]]); d = torch.tensor([[0.0]])
    q1 = torch.tensor([[5.0]]); q2 = torch.tensor([[2.0]])
    y = target_q(r, d, q1, q2, gamma=0.9)
    assert torch.allclose(y, torch.tensor([[1.0 + 0.9 * 2.0]]))
    y_done = target_q(r, torch.tensor([[1.0]]), q1, q2, gamma=0.9)
    assert torch.allclose(y_done, torch.tensor([[1.0]]))


def test_smooth_target_action_clips_noise():
    action = torch.zeros(4, 2)
    noise = torch.full((4, 2), 10.0)
    out = smooth_target_action(action, noise_clip=0.5, noise=noise)
    assert torch.allclose(out, torch.full((4, 2), 0.5))
    out2 = smooth_target_action(torch.ones(2, 2), noise_clip=0.5,
                                noise=torch.full((2, 2), 0.2))
    assert out2.max() <= 1.0


def test_soft_update():
    online = torch.nn.Linear(2, 2); target = torch.nn.Linear(2, 2)
    with torch.no_grad():
        target.weight.zero_()
    soft_update(target, online, tau=0.25)
    assert torch.allclose(target.weight, online.weight * 0.25, atol=1e-6)


def test_agent_delayed_actor_update():
    torch.manual_seed(0)
    agent = TD3Agent(policy_delay=2)
    a0 = agent.actor.net[0].weight.clone()
    for step in range(2):
        stats = agent.update(torch.randn(4, 4), torch.randn(4, 2), torch.randn(4),
                             torch.randn(4, 4), torch.zeros(4))
        if step == 0:
            # delayed: actor not updated on first step
            assert torch.allclose(agent.actor.net[0].weight, a0)
    assert not torch.allclose(agent.actor.net[0].weight, a0)
    assert stats["critic_loss"] > 0
