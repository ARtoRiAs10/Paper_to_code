import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import random
try:
    import gym
except ImportError:  # gym is optional; classes below do not require it
    gym = None

# Define the Deep Q-Network
class DQN(nn.Module):
    def __init__(self, num_actions):
        super(DQN, self).__init__()
        self.conv1 = nn.Conv2d(4, 32, 8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, 4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, 3, stride=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.fc2 = nn.Linear(512, num_actions)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

# Replay Buffer
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        state = np.expand_dims(state, 0)
        next_state = np.expand_dims(next_state, 0)
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        state, action, reward, next_state, done = zip(*random.sample(self.buffer, batch_size))
        return np.concatenate(state), action, reward, np.concatenate(next_state), done

    def __len__(self):
        return len(self.buffer)

# DQN Agent
class DQNAgent:
    def __init__(self, env, device='cuda'):
        self.env = env
        self.device = device
        self.num_actions = env.action_space.n
        
        self.policy_net = DQN(self.num_actions).to(device)
        self.target_net = DQN(self.num_actions).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.RMSprop(self.policy_net.parameters(), lr=0.00025, alpha=0.95, eps=0.01)
        self.memory = ReplayBuffer(1000000)
        
        self.gamma = 0.99
        self.batch_size = 32
        self.epsilon = 1.0
        self.epsilon_min = 0.1
        self.epsilon_decay = 1000000
        self.target_update = 10000
        self.steps = 0

    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randrange(self.num_actions)
        else:
            with torch.no_grad():
                state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                return self.policy_net(state).max(1)[1].item()

    def update_epsilon(self):
        self.epsilon = max(self.epsilon_min, 
                         1.0 - (self.steps / self.epsilon_decay) * (1.0 - self.epsilon_min))

    def train_step(self):
        if len(self.memory) < self.batch_size:
            return

        state, action, reward, next_state, done = self.memory.sample(self.batch_size)
        
        state = torch.FloatTensor(state).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        action = torch.LongTensor(action).to(self.device)
        reward = torch.FloatTensor(reward).to(self.device)
        done = torch.FloatTensor(done).to(self.device)

        q_values = self.policy_net(state).gather(1, action.unsqueeze(1)).squeeze(1)
        next_q_values = self.target_net(next_state).max(1)[0].detach()
        expected_q_values = reward + (1 - done) * self.gamma * next_q_values
        
        loss = F.mse_loss(q_values, expected_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        for param in self.policy_net.parameters():
            param.grad.data.clamp_(-1, 1)
        self.optimizer.step()

        self.steps += 1
        self.update_epsilon()
        
        if self.steps % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

# Training loop
def main():
    from wrappers import make_atari, wrap_deepmind
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    env = make_atari('PongNoFrameskip-v4')
    env = wrap_deepmind(env, frame_stack=True)
    
    agent = DQNAgent(env, device)
    episode_rewards = []
    
    for episode in range(10000):
        state = env.reset()
        total_reward = 0
        
        while True:
            # Process state for network input
            state_processed = np.array(state)
            state_processed = np.transpose(state_processed, (2, 0, 1))  # HWC to CHW
            
            action = agent.select_action(state_processed)
            next_state, reward, done, _ = env.step(action)
            reward = np.sign(reward)  # Clip rewards
            
            agent.memory.push(state, action, reward, next_state, done)
            agent.train_step()
            
            state = next_state
            total_reward += reward
            
            if done:
                episode_rewards.append(total_reward)
                print(f'Episode {episode}, Reward: {total_reward}, Epsilon: {agent.epsilon}')
                break

if __name__ == '__main__':
    main()