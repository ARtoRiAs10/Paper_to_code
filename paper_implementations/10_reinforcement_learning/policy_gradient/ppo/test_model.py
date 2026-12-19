"""Tests for PPO."""
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from PPO import PPOConfig, Actor, Critic, PPO, Memory


def _agent():
    torch.manual_seed(0)
    cfg = PPOConfig()
    cfg.K_epochs = 1
    cfg.minibatch_size = 4
    return PPO(state_dim=3, action_dim=2, config=cfg), cfg


def _fill_memory(memory, n=8):
    rng = np.random.default_rng(0)
    for _ in range(n):
        memory.states.append(rng.normal(size=3).astype(np.float32))
        memory.actions.append(1)
        memory.logprobs.append(float(np.log(0.5)))
        memory.rewards.append(1.0)
        memory.next_states.append(rng.normal(size=3).astype(np.float32))
        memory.dones.append(True)


def test_actor_probs_and_critic_shape():
    actor = Actor(3, 2)
    critic = Critic(3)
    s = torch.randn(4, 3)
    probs = actor(s)
    assert probs.shape == (4, 2)
    assert torch.allclose(probs.sum(-1), torch.ones(4), atol=1e-5)
    assert (probs >= 0).all()
    assert critic(s).shape == (4, 1)


def test_act_returns_valid_action_and_logprob():
    agent, _ = _agent()
    action, logprob = agent.act(np.zeros(3, dtype=np.float32))
    assert action in (0, 1)
    assert logprob <= 1e-6


def test_memory_clear():
    mem = Memory()
    _fill_memory(mem, 4)
    assert len(mem.states) == 4
    mem.clear()
    assert mem.states == [] and mem.actions == [] and len(mem.states) == 0


def test_update_returns_finite_losses_and_updates_weights():
    agent, _ = _agent()
    mem = Memory()
    _fill_memory(mem, 8)
    a0 = agent.actor.net[0].weight.clone()
    c0 = agent.critic.net[0].weight.clone()
    stats = agent.update(mem)
    assert np.isfinite(stats["actor_loss"]) and np.isfinite(stats["critic_loss"])
    assert not torch.allclose(agent.actor.net[0].weight, a0)
    assert not torch.allclose(agent.critic.net[0].weight, c0)


def test_ppo_increases_probability_of_preferred_action():
    torch.manual_seed(0)
    cfg = PPOConfig()
    cfg.K_epochs = 4
    cfg.minibatch_size = 8
    cfg.entropy_coef = 0.0
    agent = PPO(3, 2, cfg)
    mem = Memory()
    rng = np.random.default_rng(0)
    # all data prefers action 1 (reward 1 vs 0), old policy ~uniform
    for i in range(16):
        s = rng.normal(size=3).astype(np.float32)
        mem.states.append(s)
        mem.actions.append(1 if i % 2 == 0 else 0)
        mem.logprobs.append(float(np.log(0.5)))
        mem.rewards.append(1.0 if i % 2 == 0 else 0.0)
        mem.next_states.append(s)
        mem.dones.append(True)
    state = torch.tensor(mem.states[0])
    before = agent.actor(state)[1].item()
    for _ in range(5):
        agent.update(mem)
    after = agent.actor(state)[1].item()
    assert after > before
