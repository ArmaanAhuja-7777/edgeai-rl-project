import gymnasium as gym
import numpy as np
import pygame

# Initialize the environment
env = gym.make("MountainCar-v0", render_mode="human")
env.reset()

# Q-learning parameters
LEARNING_RATE = 0.1
DISCOUNT = 0.95
EPISODES = 25000
SHOW_EVERY = 2000

# Epsilon parameters for epsilon-greedy strategy
epsilon = 0.5
START_EPSILON_DECAYING = 1
END_EPSILON_DECAYING = EPISODES // 2
epsilon_decay_value = epsilon / (END_EPSILON_DECAYING - START_EPSILON_DECAYING)

# Discretization of the continuous state space
DISCRETE_OS_SIZE = [20] * len(env.observation_space.high)
discrete_os_win_size = (env.observation_space.high - env.observation_space.low) / DISCRETE_OS_SIZE

# Initialize Q-table
q_table = np.random.uniform(low=-2, high=0, size=(DISCRETE_OS_SIZE + [env.action_space.n]))

def get_discrete_state(state):
    """Converts a continuous state to a discrete state."""
    if state is None:
        # Handle the case where state is None, perhaps by returning a default state
        return tuple([0] * len(env.observation_space.low))
        
    discrete_state = (state - env.observation_space.low) / discrete_os_win_size
    return tuple(discrete_state.astype(np.int32))


# --- Training Loop ---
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
            # Get action from Q-table
            action = np.argmax(q_table[discrete_state])
        else:
            # Get random action
            action = np.random.randint(0, env.action_space.n)

        new_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        new_discrete_state = get_discrete_state(new_state)

        if render:
            env.render()

        # If simulation did not end yet after last step - update Q table
        if not done:
            # Maximum possible Q value in next step (for new state)
            max_future_q = np.max(q_table[new_discrete_state])

            # Current Q value (for current state and performed action)
            current_q = q_table[discrete_state + (action,)]

            # And here's our equation for a new Q value for current state and action
            new_q = (1 - LEARNING_RATE) * current_q + LEARNING_RATE * (reward + DISCOUNT * max_future_q)
            q_table[discrete_state + (action,)] = new_q

        # Simulation ended (for any reason) - if goal position is achived - update Q value with reward directly
        elif new_state[0] >= env.unwrapped.goal_position:
            print(f"We made it on episode {episode}")
            q_table[discrete_state + (action,)] = 0

        discrete_state = new_discrete_state

    # Decaying is being done every episode if episode number is within decaying range
    if END_EPSILON_DECAYING >= episode >= START_EPSILON_DECAYING:
        epsilon -= epsilon_decay_value


# --- Run a final test episode with the learned policy ---
print("Training finished. Running a test episode with the learned policy.")

# Reset the environment for the final test run
state, _ = env.reset()
discrete_state = get_discrete_state(state)
done = False

while not done:
    # Choose the best action from the Q-table
    action = np.argmax(q_table[discrete_state])
    
    # Step the environment
    new_state, _, terminated, truncated, _ = env.step(action)
    done = terminated or truncated
    
    # Update the state
    discrete_state = get_discrete_state(new_state)
    
    # Render the environment
    env.render()

env.close()
print("Test episode finished.")
