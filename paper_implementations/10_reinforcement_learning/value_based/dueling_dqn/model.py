"""Dueling DQN (Wang et al. 2016): Q(s,a) = V(s) + A(s,a) - mean_a A(s,a)."""
from __future__ import annotations
import torch
import torch.nn as nn

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class DuelingQNetwork(nn.Module):
    def __init__(self, obs_dim: int = 4, num_actions: int = 2, hidden: int = 32):
        super().__init__()
        self.feature = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU())
        self.value_stream = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                          nn.Linear(hidden, 1))
        self.advantage_stream = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                              nn.Linear(hidden, num_actions))

    def forward(self, x):
        feats = self.feature(x)
        value = self.value_stream(feats)                 # (B, 1)
        advantage = self.advantage_stream(feats)         # (B, A)
        return value + advantage - advantage.mean(dim=-1, keepdim=True)

    def decompose(self, x):
        feats = self.feature(x)
        return self.value_stream(feats), self.advantage_stream(feats)


def build_model(config: Config = None) -> DuelingQNetwork:
    if config is None:
        config = get_config("smoke")
    return DuelingQNetwork(obs_dim=config.model_kwargs.get("obs_dim", 4),
                           num_actions=config.model_kwargs.get("num_actions", 2),
                           hidden=config.model_kwargs.get("hidden", 32))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    v, a = m.decompose(torch.randn(2, 4))
    print("V:", v.shape, "A:", a.shape, "Q:", m(torch.randn(2, 4)).shape)
