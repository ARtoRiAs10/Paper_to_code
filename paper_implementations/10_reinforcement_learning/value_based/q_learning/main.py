from environment import GridWorld
from q_learning import QLearning

if __name__ == "__main__":
    env = GridWorld(size=5)
    q_learning = QLearning(env, alpha=0.1, gamma=0.99, epsilon=0.1)
    q_learning.train(episodes=1000)
    
    # Test the learned policy
    state = env.reset()
    done = False
    while not done:
        action = np.argmax(q_learning.q_table[state[0], state[1], :])
        next_state, reward, done = env.step(action)
        print(f"State: {state}, Action: {action}, Next State: {next_state}, Reward: {reward}")
        state = next_state