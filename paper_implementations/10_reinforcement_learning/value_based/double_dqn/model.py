"""Double DQN (van Hasselt et al. 2016)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int = 4, num_actions: int = 2, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, num_actions))

    def forward(self, x):
        return self.net(x)


def double_dqn_target(online: QNetwork, target: QNetwork, next_obs: torch.Tensor,
                      rewards: torch.Tensor, dones: torch.Tensor, gamma: float = 0.99) -> torch.Tensor:
    """y = r + gamma * (1 - done) * Q_target(s', argmax_a Q_online(s', a))."""
    with torch.no_grad():
        next_actions = online(next_obs).argmax(dim=-1, keepdim=True)
        next_q = target(next_obs).gather(1, next_actions).squeeze(1)
        return rewards + gamma * (1.0 - dones.float()) * next_q


def dqn_loss(online: QNetwork, target: QNetwork, obs, actions, rewards, next_obs, dones,
             gamma: float = 0.99):
    q = online(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
    y = double_dqn_target(online, target, next_obs, rewards, dones, gamma)
    return F.smooth_l1_loss(q, y)


class DoubleDQNAgent:
    def __init__(self, obs_dim: int = 4, num_actions: int = 2, hidden: int = 32,
                 lr: float = 1e-3, gamma: float = 0.99):
        self.online = QNetwork(obs_dim, num_actions, hidden)
        self.target = QNetwork(obs_dim, num_actions, hidden)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.gamma = gamma

    def select_action(self, obs: torch.Tensor, epsilon: float = 0.0) -> int:
        if torch.rand(1).item() < epsilon:
            return int(torch.randint(0, self.online.net[-1].out_features, (1,)).item())
        with torch.no_grad():
            return int(self.online(obs.unsqueeze(0)).argmax(dim=-1).item())

    def train_step(self, obs, actions, rewards, next_obs, dones):
        self.optimizer.zero_grad()
        loss = dqn_loss(self.online, self.target, obs, actions, rewards, next_obs, dones, self.gamma)
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def sync_target(self):
        self.target.load_state_dict(self.online.state_dict())


def build_model(config: Config = None) -> QNetwork:
    if config is None:
        config = get_config("smoke")
    return QNetwork(obs_dim=config.model_kwargs.get("obs_dim", 4),
                    num_actions=config.model_kwargs.get("num_actions", 2),
                    hidden=config.model_kwargs.get("hidden", 32))


if __name__ == "__main__":
    agent = DoubleDQNAgent()
    obs = torch.randn(4, 4)
    loss = agent.train_step(obs, torch.randint(0, 2, (4,)), torch.randn(4),
                            torch.randn(4, 4), torch.zeros(4))
    print("Double DQN loss:", loss)
