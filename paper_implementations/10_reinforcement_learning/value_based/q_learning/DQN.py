"""
DQN (Deep Q-Network) — Complete Implementation

Reference: "Human-level control through deep reinforcement learning"
(Mnih et al., 2015) — Nature
arXiv: 1312.5602
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random
import gymnasium as gym


# ============================================================
# Model
# ============================================================
class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, output_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


# ============================================================
# Replay Buffer
# ============================================================
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.FloatTensor(np.array(states)),
            torch.LongTensor(actions),
            torch.FloatTensor(rewards),
            torch.FloatTensor(np.array(next_states)),
            torch.BoolTensor(dones),
        )

    def __len__(self):
        return len(self.buffer)


# ============================================================
# DQN Agent
# ============================================================
class DQNAgent:
    def __init__(
        self,
        state_dim,
        action_dim,
        lr=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=500,
        buffer_capacity=10000,
        batch_size=64,
        target_update=10,
        device=None,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update
        self.steps_done = 0

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Networks
        self.policy_net = DQN(state_dim, action_dim).to(self.device)
        self.target_net = DQN(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)

        # Replay buffer
        self.memory = ReplayBuffer(buffer_capacity)

    def select_action(self, state, evaluate=False):
        """Epsilon-greedy action selection."""
        if evaluate or random.random() > self.epsilon:
            with torch.no_grad():
                state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.policy_net(state)
                return q_values.max(1)[1].item()
        else:
            return random.randrange(self.action_dim)

    def update_epsilon(self):
        """Exponential epsilon decay."""
        self.epsilon = self.epsilon_end + (1.0 - self.epsilon_end) * \
            np.exp(-1.0 * self.steps_done / self.epsilon_decay)
        self.steps_done += 1

    def optimize_model(self):
        """Single optimization step."""
        if len(self.memory) < self.batch_size:
            return None

        # Sample batch
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # Current Q values
        q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Next Q values (from target network)
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * (~dones))

        # Loss
        loss = nn.MSELoss()(q_values, target_q_values)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        return loss.item()

    def update_target_net(self):
        """Hard update target network."""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, path):
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps_done': self.steps_done,
        }, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.steps_done = checkpoint['steps_done']


# ============================================================
# Training Loop
# ============================================================
def train_dqn(
    env_name="CartPole-v1",
    episodes=500,
    max_steps=500,
    **agent_kwargs
):
    """Train DQN on a Gymnasium environment."""
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = DQNAgent(state_dim, action_dim, **agent_kwargs)

    episode_rewards = []
    episode_losses = []

    print(f"Training DQN on {env_name}")
    print(f"State dim: {state_dim}, Action dim: {action_dim}")
    print(f"Device: {agent.device}")

    for episode in range(episodes):
        state, _ = env.reset()
        episode_reward = 0
        episode_loss = []

        for step in range(max_steps):
            # Select action
            action = agent.select_action(state)

            # Step environment
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Store transition
            agent.memory.push(state, action, reward, next_state, done)

            # Optimize
            loss = agent.optimize_model()
            if loss is not None:
                episode_loss.append(loss)

            # Update epsilon
            agent.update_epsilon()

            state = next_state
            episode_reward += reward

            if done:
                break

        # Update target network
        if episode % agent.target_update == 0:
            agent.update_target_net()

        episode_rewards.append(episode_reward)
        episode_losses.append(np.mean(episode_loss) if episode_loss else 0)

        # Logging
        if (episode + 1) % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:])
            avg_loss = np.mean([l for l in episode_losses[-50:] if l > 0]) if episode_losses else 0
            print(f"Episode {episode+1}/{episodes} | "
                  f"Avg Reward (50): {avg_reward:.1f} | "
                  f"Avg Loss: {avg_loss:.4f} | "
                  f"Epsilon: {agent.epsilon:.3f}")

        # Early stopping if solved (CartPole)
        if env_name == "CartPole-v1" and len(episode_rewards) >= 100:
            if np.mean(episode_rewards[-100:]) >= 475:
                print(f"\nEnvironment solved in {episode+1} episodes!")
                break

    env.close()
    return agent, episode_rewards, episode_losses


def evaluate_agent(agent, env_name="CartPole-v1", episodes=10, render=False):
    """Evaluate trained agent."""
    env = gym.make(env_name, render_mode="human" if render else None)
    rewards = []

    for _ in range(episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False

        while not done:
            action = agent.select_action(state, evaluate=True)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward

        rewards.append(episode_reward)

    env.close()
    print(f"Evaluation over {episodes} episodes: "
          f"Mean reward = {np.mean(rewards):.1f} ± {np.std(rewards):.1f}")
    return rewards


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    # Train on CartPole
    agent, rewards, losses = train_dqn(
        env_name="CartPole-v1",
        episodes=500,
        lr=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=500,
        buffer_capacity=10000,
        batch_size=64,
        target_update=10,
    )

    # Save model
    agent.save("dqn_cartpole.pt")
    print("Model saved to dqn_cartpole.pt")

    # Evaluate
    evaluate_agent(agent, episodes=10, render=False)