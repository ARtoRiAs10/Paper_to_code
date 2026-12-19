"""REINFORCE policy-gradient on CartPole (Williams 1992)."""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


class PolicyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 128)
        self.fc2 = nn.Linear(128, 2)
        self.dropout = nn.Dropout(p=0.6)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return torch.softmax(x, dim=1)


def calculate_discounted_rewards(rewards, gamma=0.99):
    """Discounted returns G_t = sum_{k>=0} gamma^k r_{t+k}."""
    discounted = []
    R = 0
    for r in reversed(rewards):
        R = r + gamma * R
        discounted.insert(0, R)
    return torch.tensor(discounted)


def generate_episode(policy, env, max_steps=1000):
    """Roll out one episode with the current policy."""
    states, log_probs, rewards = [], [], []
    reset_out = env.reset()
    state = reset_out[0] if isinstance(reset_out, tuple) else reset_out
    for _ in range(max_steps):
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        probs = policy(state_tensor)
        distribution = Categorical(probs)
        action = distribution.sample()
        step_out = env.step(action.item())
        if len(step_out) == 5:
            next_state, reward, terminated, truncated, _ = step_out
            done = terminated or truncated
        else:
            next_state, reward, done, _ = step_out
        states.append(state)
        log_probs.append(distribution.log_prob(action))
        rewards.append(reward)
        state = next_state
        if done:
            break
    return states, log_probs, rewards


def train(episodes=1000, lr=1e-2, gamma=0.99):
    try:
        import gymnasium as gym
    except ImportError:
        import gym
    env = gym.make("CartPole-v1")
    policy = PolicyNetwork()
    optimizer = optim.Adam(policy.parameters(), lr=lr)
    for episode in range(episodes):
        states, log_probs, rewards = generate_episode(policy, env)
        discounted_rewards = calculate_discounted_rewards(rewards, gamma)
        discounted_rewards = (discounted_rewards - discounted_rewards.mean()) / (discounted_rewards.std() + 1e-9)
        policy_loss = [-log_prob * reward for log_prob, reward in zip(log_probs, discounted_rewards)]
        optimizer.zero_grad()
        loss = torch.stack(policy_loss).sum()
        loss.backward()
        optimizer.step()
    return policy


if __name__ == "__main__":
    train()
