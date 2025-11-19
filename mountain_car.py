import gymnasium as gym
import numpy as np
import pygame


env = gym.make("MountainCar-v0", render_mode="human")
env.reset()


LEARNING_RATE = 0.1
DISCOUNT = 0.95
EPISODES = 25000
SHOW_EVERY = 2000


epsilon = 0.5
START_EPSILON_DECAYING = 1
END_EPSILON_DECAYING = EPISODES // 2
epsilon_decay_value = epsilon / (END_EPSILON_DECAYING - START_EPSILON_DECAYING)


DISCRETE_OS_SIZE = [20] * len(env.observation_space.high)
discrete_os_win_size = (env.observation_space.high - env.observation_space.low) / DISCRETE_OS_SIZE


q_table = np.random.uniform(low=-2, high=0, size=(DISCRETE_OS_SIZE + [env.action_space.n]))

def get_discrete_state(state):
    """Converts a continuous state to a discrete state."""
    if state is None:
        
        return tuple([0] * len(env.observation_space.low))
        
    discrete_state = (state - env.observation_space.low) / discrete_os_win_size
    return tuple(discrete_state.astype(np.int32))



for episode in range(EPISODES):
    discrete_state = get_discrete_state(env.reset()[0])
    done = False

    if episode % SHOW_EVERY == 0:
        print(f"Episode: {episode}")
        render = True
    else:
        render = False

    while not done:
        if np.random.random() > epsilon:
            
            action = np.argmax(q_table[discrete_state])
        else:
            
            action = np.random.randint(0, env.action_space.n)

        new_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        new_discrete_state = get_discrete_state(new_state)

        if render:
            env.render()

        
        if not done:
            
            max_future_q = np.max(q_table[new_discrete_state])

            
            current_q = q_table[discrete_state + (action,)]

            
            new_q = (1 - LEARNING_RATE) * current_q + LEARNING_RATE * (reward + DISCOUNT * max_future_q)
            q_table[discrete_state + (action,)] = new_q

        
        elif new_state[0] >= env.unwrapped.goal_position:
            print(f"We made it on episode {episode}")
            q_table[discrete_state + (action,)] = 0

        discrete_state = new_discrete_state

    
    if END_EPSILON_DECAYING >= episode >= START_EPSILON_DECAYING:
        epsilon -= epsilon_decay_value



print("Training finished. Running a test episode with the learned policy.")


state, _ = env.reset()
discrete_state = get_discrete_state(state)
done = False

while not done:
    
    action = np.argmax(q_table[discrete_state])
    
    
    new_state, _, terminated, truncated, _ = env.step(action)
    done = terminated or truncated
    
    
    discrete_state = get_discrete_state(new_state)
    
    
    env.render()

env.close()
print("Test episode finished.")
