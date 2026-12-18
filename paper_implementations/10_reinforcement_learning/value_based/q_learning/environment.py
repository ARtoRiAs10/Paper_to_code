import numpy as np

class GridWorld:
    def __init__(self, size=5):
        self.size = size
        self.goal = (size-1, size-1)
        self.state = (0, 0)
    
    def reset(self):
        self.state = (0, 0)
        return self.state
    
    def step(self, action):
        x, y = self.state
        if action == 0:   # Up
            x = max(x-1, 0)
        elif action == 1: # Down
            x = min(x+1, self.size-1)
        elif action == 2: # Left
            y = max(y-1, 0)
        elif action == 3: # Right
            y = min(y+1, self.size-1)
        
        self.state = (x, y)
        reward = 1 if self.state == self.goal else 0
        done = self.state == self.goal
        return self.state, reward, done