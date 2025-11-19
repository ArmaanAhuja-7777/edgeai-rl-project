import numpy as np
from constants import DISCRETE_OS_SIZE, LEARNING_RATE, DISCOUNT

class QLearningAgent:
    def __init__(self, action_space_n):
        self.action_space_n = action_space_n
        self.q_table = np.random.uniform(low=-2, high=0, size=(DISCRETE_OS_SIZE + [self.action_space_n]))

    def get_action(self, state, epsilon):
        if np.random.random() > epsilon:
            return np.argmax(self.q_table[state])
        else:
            return np.random.randint(0, self.action_space_n)

    def update_q_table(self, discrete_state, action, new_discrete_state, reward, done, new_state_unwrapped, goal_position):
        if not done:
            max_future_q = np.max(self.q_table[new_discrete_state])
            current_q = self.q_table[discrete_state + (action,)]
            new_q = (1 - LEARNING_RATE) * current_q + LEARNING_RATE * (reward + DISCOUNT * max_future_q)
            self.q_table[discrete_state + (action,)] = new_q
        elif new_state_unwrapped[0] >= goal_position:
            self.q_table[discrete_state + (action,)] = 0
