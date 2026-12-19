import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# Hyperparameters
class PPOConfig:
    def __init__(self):
        self.lr_actor = 3e-4
        self.lr_critic = 1e-3
        self.gamma = 0.99
        self.lambda_ = 0.95
        self.eps_clip = 0.2
        self.K_epochs = 4
        self.batch_size = 2048
        self.minibatch_size = 64
        self.entropy_coef = 0.01

# Neural networks
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Actor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, action_dim),
            nn.Softmax(dim=-1)
        )
    
    def forward(self, state):
        return self.net(state)

class Critic(nn.Module):
    def __init__(self, state_dim):
        super(Critic, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
    
    def forward(self, state):
        return self.net(state)

# PPO Agent
class PPO:
    def __init__(self, state_dim, action_dim, config):
        self.config = config
        self.actor = Actor(state_dim, action_dim)
        self.critic = Critic(state_dim)
        self.optimizer_actor = optim.Adam(self.actor.parameters(), lr=config.lr_actor)
        self.optimizer_critic = optim.Adam(self.critic.parameters(), lr=config.lr_critic)
        self.MseLoss = nn.MSELoss()

    def act(self, state):
        state = torch.FloatTensor(state)
        probs = self.actor(state)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        action_logprob = dist.log_prob(action)
        return action.item(), action_logprob.item()

    def update(self, memory):
        # Convert to tensors
        states = torch.FloatTensor(np.array(memory.states))
        actions = torch.LongTensor(np.array(memory.actions))
        old_logprobs = torch.FloatTensor(np.array(memory.logprobs))
        rewards = torch.FloatTensor(np.array(memory.rewards))
        next_states = torch.FloatTensor(np.array(memory.next_states))
        dones = torch.FloatTensor(np.array(memory.dones))

        # Compute advantages with GAE
        with torch.no_grad():
            values = self.critic(states).squeeze(-1)
            next_values = self.critic(next_states).squeeze(-1)
            next_values = next_values * (1 - dones)
            
            deltas = rewards + self.config.gamma * next_values - values
            advantages = torch.zeros_like(deltas)
            gae = 0.0
            
            for t in reversed(range(len(deltas))):
                gae = deltas[t] + self.config.gamma * self.config.lambda_ * (1 - dones[t]) * gae
                advantages[t] = gae
            
            returns = advantages + values
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Optimize policy for K epochs
        for _ in range(self.config.K_epochs):
            indices = np.arange(len(states))
            np.random.shuffle(indices)
            
            for start in range(0, len(states), self.config.minibatch_size):
                end = start + self.config.minibatch_size
                idx = indices[start:end]
                
                batch_states = states[idx]
                batch_actions = actions[idx]
                batch_old_logprobs = old_logprobs[idx]
                batch_advantages = advantages[idx]
                batch_returns = returns[idx]

                # Evaluate current policy
                probs = self.actor(batch_states)
                dist = torch.distributions.Categorical(probs)
                logprobs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()
                
                ratios = torch.exp(logprobs - batch_old_logprobs)
                surr1 = ratios * batch_advantages
                surr2 = torch.clamp(ratios, 1 - self.config.eps_clip, 1 + self.config.eps_clip) * batch_advantages
                
                actor_loss = -torch.min(surr1, surr2).mean() - self.config.entropy_coef * entropy
                critic_loss = self.MseLoss(self.critic(batch_states).squeeze(-1), batch_returns)

                # Update actor
                self.optimizer_actor.zero_grad()
                actor_loss.backward()
                self.optimizer_actor.step()

                # Update critic
                self.optimizer_critic.zero_grad()
                critic_loss.backward()
                self.optimizer_critic.step()
        return {"actor_loss": float(actor_loss), "critic_loss": float(critic_loss)}

class Memory:
    def __init__(self):
        self.states = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.next_states = []
        self.dones = []
    
    def clear(self):
        self.states = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.next_states = []
        self.dones = []

# Training loop
def train():
    try:
        import gymnasium as gym
    except ImportError:  # pragma: no cover
        import gym
    config = PPOConfig()
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    ppo = PPO(state_dim, action_dim, config)
    memory = Memory()
    
    max_episodes = 500
    total_steps = 0
    
    for episode in range(max_episodes):
        reset_out = env.reset()
        state = reset_out[0] if isinstance(reset_out, tuple) else reset_out
        episode_reward = 0
        done = False
        
        while not done:
            # Collect data
            for _ in range(config.batch_size):
                action, logprob = ppo.act(state)
                step_out = env.step(action)
                if len(step_out) == 5:
                    next_state, reward, terminated, truncated, _ = step_out
                    done = terminated or truncated
                else:
                    next_state, reward, done, _ = step_out
                
                memory.states.append(state)
                memory.actions.append(action)
                memory.logprobs.append(logprob)
                memory.rewards.append(reward)
                memory.next_states.append(next_state)
                memory.dones.append(done)
                
                state = next_state
                episode_reward += reward
                total_steps += 1
                
                if done:
                    reset_out = env.reset()
                    state = reset_out[0] if isinstance(reset_out, tuple) else reset_out
                    break
            
            # Update policy
            if len(memory.states) >= config.minibatch_size:
                ppo.update(memory)
                memory.clear()
        
        print(f'Episode {episode+1}, Reward: {episode_reward}')

if __name__ == '__main__':
    train()