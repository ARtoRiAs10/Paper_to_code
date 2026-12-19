"""Decision Transformer (Chen et al. 2021)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class DecisionTransformer(nn.Module):
    def __init__(self, state_dim: int = 4, act_dim: int = 4, hidden_dim: int = 32,
                 n_heads: int = 2, n_layers: int = 1, max_len: int = 16):
        super().__init__()
        self.state_embed = nn.Linear(state_dim, hidden_dim)
        self.action_embed = nn.Embedding(act_dim, hidden_dim)
        self.return_embed = nn.Linear(1, hidden_dim)
        self.time_embed = nn.Embedding(max_len, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim * 4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(hidden_dim)
        self.action_head = nn.Linear(hidden_dim, act_dim)
        self.state_head = nn.Linear(hidden_dim, state_dim)
        self.max_len = max_len

    def forward(self, states, actions, returns_to_go, timesteps):
        """states (B,T,S), actions (B,T) int, returns_to_go (B,T,1), timesteps (B,T) int."""
        B, T, _ = states.shape
        assert T <= self.max_len
        h = (self.state_embed(states)
             + self.action_embed(actions)
             + self.return_embed(returns_to_go)
             + self.time_embed(timesteps))
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=states.device), diagonal=1)
        h = self.encoder(h, mask=causal)
        h = self.norm(h)
        return self.action_head(h), self.state_head(h)

    def get_action(self, states, actions, returns_to_go, timesteps):
        logits, _ = self.forward(states, actions, returns_to_go, timesteps)
        return logits[:, -1, :].argmax(dim=-1)


if __name__ == "__main__":
    m = DecisionTransformer()
    B, T = 2, 6
    logits, _ = m(torch.randn(B, T, 4), torch.randint(0, 4, (B, T)),
                  torch.randn(B, T, 1), torch.arange(T).unsqueeze(0).expand(B, T))
    print("DT logits:", logits.shape)
