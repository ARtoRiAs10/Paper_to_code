"""Twin Delayed DDPG (Fujimoto et al. 2018)."""
from __future__ import annotations
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(in_dim, out_dim, hidden=32):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, out_dim))


class Actor(nn.Module):
    def __init__(self, obs_dim: int = 4, act_dim: int = 2, hidden: int = 32):
        super().__init__()
        self.net = mlp(obs_dim, act_dim, hidden)

    def forward(self, obs):
        return torch.tanh(self.net(obs))


class Critic(nn.Module):
    def __init__(self, obs_dim: int = 4, act_dim: int = 2, hidden: int = 32):
        super().__init__()
        self.q1 = mlp(obs_dim + act_dim, 1, hidden)
        self.q2 = mlp(obs_dim + act_dim, 1, hidden)

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)


def target_q(reward, done, next_q1, next_q2, gamma=0.99):
    """y = r + gamma (1 - done) min(Q1', Q2')."""
    return reward + gamma * (1.0 - done) * torch.minimum(next_q1, next_q2)


def smooth_target_action(action: torch.Tensor, policy_noise: float = 0.2,
                         noise_clip: float = 0.5, noise: torch.Tensor = None):
    """Add clipped Gaussian noise and clip to [-1, 1] (target policy smoothing)."""
    if noise is None:
        noise = torch.randn_like(action) * policy_noise
    noise = noise.clamp(-noise_clip, noise_clip)
    return (action + noise).clamp(-1.0, 1.0)


def critic_loss(q1, q2, target):
    return F.mse_loss(q1, target) + F.mse_loss(q2, target)


def soft_update(target: nn.Module, online: nn.Module, tau: float = 0.005):
    with torch.no_grad():
        for p_t, p_o in zip(target.parameters(), online.parameters()):
            p_t.data.mul_(1 - tau).add_(p_o.data, alpha=tau)


class TD3Agent:
    def __init__(self, obs_dim=4, act_dim=2, hidden=32, lr=3e-4, gamma=0.99,
                 tau=0.005, policy_noise=0.2, noise_clip=0.5, policy_delay=2):
        self.actor = Actor(obs_dim, act_dim, hidden)
        self.actor_target = copy.deepcopy(self.actor)
        self.critic = Critic(obs_dim, act_dim, hidden)
        self.critic_target = copy.deepcopy(self.critic)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.gamma, self.tau = gamma, tau
        self.policy_noise, self.noise_clip = policy_noise, noise_clip
        self.policy_delay = policy_delay
        self.total_iters = 0

    def update(self, obs, actions, rewards, next_obs, dones):
        with torch.no_grad():
            next_actions = smooth_target_action(self.actor_target(next_obs),
                                                self.policy_noise, self.noise_clip)
            nq1, nq2 = self.critic_target(next_obs, next_actions)
            target = target_q(rewards.view(-1, 1), dones.view(-1, 1), nq1, nq2, self.gamma)
        q1, q2 = self.critic(obs, actions)
        c_loss = critic_loss(q1, q2, target)
        self.critic_opt.zero_grad(); c_loss.backward(); self.critic_opt.step()

        self.total_iters += 1
        a_loss = torch.tensor(0.0)
        if self.total_iters % self.policy_delay == 0:
            a_loss = -self.critic.q1(torch.cat([obs, self.actor(obs)], dim=-1)).mean()
            self.actor_opt.zero_grad(); a_loss.backward(); self.actor_opt.step()
            soft_update(self.actor_target, self.actor, self.tau)
            soft_update(self.critic_target, self.critic, self.tau)
        return {"critic_loss": c_loss.item(), "actor_loss": float(a_loss)}


if __name__ == "__main__":
    agent = TD3Agent()
    print(agent.update(torch.randn(4, 4), torch.randn(4, 2), torch.randn(4),
                       torch.randn(4, 4), torch.zeros(4)))
