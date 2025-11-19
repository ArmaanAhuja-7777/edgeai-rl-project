from environment import MountainCarEnvironment
from agent import QLearningAgent
import constants as c
import matplotlib.pyplot as plt
import numpy as np

def train():
    """Trains the agent and plots the rewards in real-time."""
    env = MountainCarEnvironment()
    agent = QLearningAgent(action_space_n=env.action_space_n)
    epsilon = c.EPSILON
    episode_rewards = []

    # --- Set up the plot for live updating ---
    plt.ion()  # Turn on interactive mode
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_title("Performance: Moving Average of Rewards per Episode")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Average Reward (Over 100 episodes)")
    ax.grid(True)
    line, = ax.plot([], [], 'b-') # Create an empty line object to update

    for episode in range(c.EPISODES):
        state, _ = env.reset()
        discrete_state = env.get_discrete_state(state)
        done = False
        total_reward = 0

        if episode % c.SHOW_EVERY == 0:
            print(f"Episode: {episode}")
            render_env = MountainCarEnvironment(render_mode="human")
            render_env.reset()
        else:
            render_env = None

        while not done:
            action = agent.get_action(discrete_state, epsilon)
            new_state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated
            new_discrete_state = env.get_discrete_state(new_state)

            if render_env:
                render_env.step(action)
                render_env.env.render()

            agent.update_q_table(discrete_state, action, new_discrete_state, reward, done, new_state, env.goal_position)
            discrete_state = new_discrete_state

        episode_rewards.append(total_reward)

        # --- Update the plot periodically ---
        if episode % 100 == 0 and episode > 0:
            rewards_arr = np.array(episode_rewards)
            moving_avg = np.convolve(rewards_arr, np.ones(100)/100, mode='valid')
            
            line.set_xdata(np.arange(len(moving_avg)))
            line.set_ydata(moving_avg)
            
            ax.relim()
            ax.autoscale_view()
            
            fig.canvas.draw()
            fig.canvas.flush_events()
            plt.pause(0.001)

        if c.END_EPSILON_DECAYING >= episode >= c.START_EPSILON_DECAYING:
            epsilon -= c.EPSILON_DECAY_VALUE
        
        if render_env:
            render_env.close()

    env.close()

    # --- Finalize and save the plot ---
    fig.savefig("performance_graph.png")
    print("\nTraining complete. Performance graph saved to performance_graph.png")
    plt.ioff()
    plt.close(fig)

    return agent

def test(agent):
    """Tests the trained agent."""
    print("Testing trained agent...")
    env = MountainCarEnvironment(render_mode="human")
    state, _ = env.reset()
    discrete_state = env.get_discrete_state(state)
    done = False
    while not done:
        action = agent.get_action(discrete_state, 0)  # Epsilon is 0 for testing
        new_state, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        discrete_state = env.get_discrete_state(new_state)
        env.env.render()
    env.close()

if __name__ == "__main__":
    trained_agent = train()
    test(trained_agent)
