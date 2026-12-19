"""Soft Actor-Critic (Haarnoja et al. 2018)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianPolicy(nn.Module):
    def __init__(self, obs_dim: int = 4, act_dim: int = 2, hidden: int = 32,
                 log_std_min: float = -20.0, log_std_max: float = 2.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU())
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

    def forward(self, obs):
        h = self.net(obs)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), self.log_std_min, self.log_std_max)
        return mu, log_std

    def sample(self, obs):
        mu, log_std = self.forward(obs)
        std = log_std.exp()
        eps = torch.randn_like(mu)
        action = mu + std * eps
        # log N(action | mu, std) = -((a-mu)^2)/(2 std^2) - log std - 0.5 log(2pi)
        log_prob = -0.5 * ((action - mu) / std) ** 2 - log_std - 0.5 * torch.log(torch.tensor(2 * torch.pi))
        return action, log_prob.sum(dim=-1, keepdim=True)


class TwinQ(nn.Module):
    def __init__(self, obs_dim: int = 4, act_dim: int = 2, hidden: int = 32):
        super().__init__()
        def q():
            return nn.Sequential(nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))
        self.q1 = q()
        self.q2 = q()

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)

    def min_q(self, obs, act):
        q1, q2 = self.forward(obs, act)
        return torch.min(q1, q2)


def soft_q_loss(q_pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(q_pred, target)


def soft_value_target(reward: torch.Tensor, done: torch.Tensor, next_v: torch.Tensor,
                      gamma: float = 0.99) -> torch.Tensor:
    return reward + gamma * (1.0 - done) * next_v


def actor_loss(q_new: torch.Tensor, log_prob: torch.Tensor, alpha: float = 0.2) -> torch.Tensor:
    """J_pi = E[alpha * log pi(a|s) - Q(s,a)]."""
    return (alpha * log_prob - q_new).mean()


def soft_update(target: nn.Module, online: nn.Module, tau: float = 0.005):
    with torch.no_grad():
        for p_t, p_o in zip(target.parameters(), online.parameters()):
            p_t.data.mul_(1 - tau).add_(p_o.data, alpha=tau)


class SACAgent:
    def __init__(self, obs_dim: int = 4, act_dim: int = 2, hidden: int = 32,
                 lr: float = 3e-4, gamma: float = 0.99, tau: float = 0.005, alpha: float = 0.2):
        self.policy = GaussianPolicy(obs_dim, act_dim, hidden)
        self.q = TwinQ(obs_dim, act_dim, hidden)
        self.q_target = TwinQ(obs_dim, act_dim, hidden)
        self.q_target.load_state_dict(self.q.state_dict())
        self.target_v = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                                      nn.Linear(hidden, hidden), nn.ReLU(),
                                      nn.Linear(hidden, 1))
        self.gamma, self.tau, self.alpha = gamma, tau, alpha
        self.pi_opt = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.v_opt = torch.optim.Adam(self.target_v.parameters(), lr=lr)

    def update(self, obs, actions, rewards, next_obs, dones):
        with torch.no_grad():
            next_actions, next_logp = self.policy.sample(next_obs)
            next_q = self.q_target.min_q(next_obs, next_actions) - self.alpha * next_logp
            target_q = rewards.view(-1, 1) + self.gamma * (1 - dones.view(-1, 1)) * next_q
        q1, q2 = self.q(obs, actions)
        q_loss = soft_q_loss(q1, target_q) + soft_q_loss(q2, target_q)
        self.q_opt.zero_grad(); q_loss.backward(); self.q_opt.step()

        new_actions, logp = self.policy.sample(obs)
        q_new = self.q.min_q(obs, new_actions)
        pi_loss = actor_loss(q_new, logp, self.alpha)
        self.pi_opt.zero_grad(); pi_loss.backward(); self.pi_opt.step()

        with torch.no_grad():
            v_target = self.q.min_q(obs, new_actions)
        v_pred = self.target_v(obs)
        v_loss = F.mse_loss(v_pred, v_target)
        self.v_opt.zero_grad(); v_loss.backward(); self.v_opt.step()

        soft_update(self.q_target, self.q, self.tau)
        return {"q_loss": q_loss.item(), "pi_loss": pi_loss.item(), "v_loss": v_loss.item()}


if __name__ == "__main__":
    agent = SACAgent()
    obs = torch.randn(4, 4); act = torch.randn(4, 2); nxt = torch.randn(4, 4)
    print(agent.update(obs, act, torch.randn(4), nxt, torch.zeros(4)))
