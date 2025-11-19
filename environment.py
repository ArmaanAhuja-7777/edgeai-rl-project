import gymnasium as gym
import numpy as np
from constants import DISCRETE_OS_SIZE

class MountainCarEnvironment:
    def __init__(self, render_mode=None):
        self.env = gym.make("MountainCar-v0", render_mode=render_mode)
        self.discrete_os_win_size = (self.env.observation_space.high - self.env.observation_space.low) / DISCRETE_OS_SIZE

    def reset(self):
        return self.env.reset()

    def step(self, action):
        return self.env.step(action)

    def close(self):
        self.env.close()

    def get_discrete_state(self, state):
        if state is None:
            return tuple([0] * len(self.env.observation_space.low))
        discrete_state = (state - self.env.observation_space.low) / self.discrete_os_win_size
        return tuple(discrete_state.astype(np.int32))

    @property
    def action_space_n(self):
        return self.env.action_space.n

    @property
    def goal_position(self):
        return self.env.unwrapped.goal_position
