import numpy as np

class QLearning:
    def __init__(self, env, alpha=0.1, gamma=0.99, epsilon=0.1):
        self.env = env
        self.alpha = alpha  # Learning rate
        self.gamma = gamma  # Discount factor
        self.epsilon = epsilon  # Exploration rate
        self.q_table = np.zeros((env.size, env.size, 4))  # Q-table: (x, y, action)
    
    def choose_action(self, state):
        if np.random.rand() < self.epsilon:  # Explore
            return np.random.randint(4)
        else:  # Exploit
            return np.argmax(self.q_table[state[0], state[1], :])
    
    def update(self, state, action, reward, next_state):
        best_next_action = np.argmax(self.q_table[next_state[0], next_state[1], :])
        td_target = reward + self.gamma * self.q_table[next_state[0], next_state[1], best_next_action]
        td_error = td_target - self.q_table[state[0], state[1], action]
        self.q_table[state[0], state[1], action] += self.alpha * td_error
    
    def train(self, episodes=1000):
        for episode in range(episodes):
            state = self.env.reset()
            done = False
            while not done:
                action = self.choose_action(state)
                next_state, reward, done = self.env.step(action)
                self.update(state, action, reward, next_state)
                state = next_state
            if episode % 100 == 0:
                print(f"Episode {episode}, Q-Table Sum: {np.sum(self.q_table)}")