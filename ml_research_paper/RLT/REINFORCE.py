import gym
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

# Create environment
env = gym.make('CartPole-v1')

# Policy network
class PolicyNetwork(nn.Module):
    def __init__(self):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(4, 128)
        self.fc2 = nn.Linear(128, 2)
        self.dropout = nn.Dropout(p=0.6)
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return torch.softmax(x, dim=1)

# Initialize policy and optimizer
policy = PolicyNetwork()
optimizer = optim.Adam(policy.parameters(), lr=1e-2)

def calculate_discounted_rewards(rewards, gamma=0.99):
    """Calculate discounted future rewards"""
    discounted = []
    R = 0
    for r in reversed(rewards):
        R = r + gamma * R
        discounted.insert(0, R)
    return torch.tensor(discounted)

def generate_episode(max_steps=1000):
    """Generate one episode using current policy"""
    states = []
    log_probs = []
    rewards = []
    
    state = env.reset()
    for _ in range(max_steps):
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        probs = policy(state_tensor)
        distribution = Categorical(probs)
        action = distribution.sample()
        
        next_state, reward, done, _ = env.step(action.item())
        
        states.append(state)
        log_probs.append(distribution.log_prob(action))
        rewards.append(reward)
        
        state = next_state
        if done:
            break
            
    return states, log_probs, rewards

# Training loop
for episode in range(1000):
    # Generate episode
    states, log_probs, rewards = generate_episode()
    
    # Calculate discounted rewards
    discounted_rewards = calculate_discounted_rewards(rewards)
    
    # Normalize rewards
    discounted_rewards = (discounted_rewards - discounted_rewards.mean()) / \
                        (discounted_rewards.std() + 1e-9)
    
    # Calculate policy loss
    policy_loss = []
    for log_prob, reward in zip(log_probs, discounted_rewards):
        policy_loss.append(-log_prob * reward)
    
    # Update policy
    optimizer.zero_grad()
    policy_loss = torch.stack(policy_loss).sum()
    policy_loss.backward()
    optimizer.step()
    
    # Print progress
    if episode % 50 == 0:
        print(f'Episode {episode}, Total reward: {sum(rewards)}')

env.close()