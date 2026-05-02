import numpy as np
import random
import matplotlib.pyplot as plt
import seaborn as sns
import time
# Import your custom environment
from envs.simple_dungeonworld_env import DungeonMazeEnv, Actions, Directions
import copy
def get_state(obs):
    """
    Convert the environment's observation dict into a simpler (x, y, direction) tuple.
    (x, y) here means:
      x -> horizontal index (width),
      y -> vertical index (height).
    The environment provides robot_position as [y, x], so we swap them.
    """
    y, x = obs["robot_position"]  # Provided as [y, x]
    d = obs["robot_direction"]
    return (x, y, d)

def q_learning(
    env,
    num_episodes=2000,
    max_steps=100,
    alpha=0.1,    
    gamma=0.99,   
    epsilon=0.1  
):
    grid_size = env.grid_size
    n_actions = env.action_space.n

    Q = np.zeros((grid_size, grid_size, 4, n_actions))
    prev_Q = None
    convergence_speeds = []
    success_count = 0
    convergence_speed = float("inf")  # Initialize with a high value to allow at least one iteration


    for episode in range(num_episodes):
        obs, _ = env.reset(seed=2)
        state_x, state_y, state_d = obs["robot_position"][1], obs["robot_position"][0], obs["robot_direction"]
        done = False
        truncated = False

        for _ in range(max_steps):
            action = env.action_space.sample() if random.random() < epsilon else np.argmax(Q[state_x, state_y, state_d, :])
            next_obs, reward, done, truncated, _ = env.step(action)
            next_x, next_y, next_d = next_obs["robot_position"][1], next_obs["robot_position"][0], next_obs["robot_direction"]

            best_next_a = np.argmax(Q[next_x, next_y, next_d, :]) if not done and not truncated else 0
            Q[state_x, state_y, state_d, action] += alpha * (reward + gamma * Q[next_x, next_y, next_d, best_next_a] - Q[state_x, state_y, state_d, action])

            state_x, state_y, state_d = next_x, next_y, next_d
            if done or truncated:
                break

        # Calculate convergence speed
        if prev_Q is not None:
            convergence_speed = calculate_convergence_speed(Q, prev_Q)
            convergence_speeds.append(convergence_speed)
            print(f"Episode {episode+1}: Convergence Speed: {convergence_speed:.4f}")
        prev_Q = copy.deepcopy(Q)  # Store previous Q-values


        if convergence_speed < 1e-4 or success_count / (episode + 1) > 0.8:
            print("✅ Converged! Stopping training.")
            break

    return Q, convergence_speeds


# Placeholder function to visualize the Q-learning outputs.
def plot_q_value_heatmap(Q, grid_size):
    # Max Q-value for each state-action pair across all directions (0..3)
    state_values = np.max(Q, axis=3)  # Max Q-value per state-action pair

    # Average the Q-values over all directions (0..3) for each state (x, y)
    averaged_values = np.mean(state_values, axis=2)  # Average over directions
    
    # Optionally: If you want a specific visualization per direction:
    # For each grid cell, take the max value across all directions
    for x in range(grid_size):
        for y in range(grid_size):
            averaged_values[y, x] = np.mean(np.max(Q[x, y], axis=1))  # Avg reward from Q-table

    # Plot heatmap using seaborn
    plt.figure(figsize=(8, 6))
    sns.heatmap(averaged_values.T, annot=True, fmt=".1f", cmap="coolwarm", cbar=True)

    # Titles and labels
    plt.title("Q-Value Heatmap (Max over actions)")
    plt.xlabel("X-axis (Width)")
    plt.ylabel("Y-axis (Height)")

    # Optionally, reverse y-axis to match the grid layout if needed
    # plt.gca().invert_yaxis()

    # Show the heatmap
    plt.show()

def calculate_convergence_speed(Q, prev_Q):
    """
    Calculates convergence speed using the mean absolute difference 
    of the Q-values for each state-action pair.
    
    Formula:
        convergence_speed = mean(|Q(s,a) - prev_Q(s,a)|)
    """
    return np.mean(np.abs(Q - prev_Q))  # Element-wise absolute difference



def plot_convergence_speed(convergence_speeds):
    plt.figure(figsize=(8, 6))
    plt.plot(range(1, len(convergence_speeds) + 1), convergence_speeds, marker='o', linestyle='-', color='b')
    plt.xlabel("Iteration")
    plt.ylabel("Convergence Speed")
    plt.title("Convergence Speed Over Iterations")
    plt.grid()
    plt.show()

def plot_policy(path, grid_size, target_pos):
    """
    Visualizes the optimal path trajectory taken by the agent.
    """
    path_grid = np.full((grid_size, grid_size), '', dtype=str)
    
    for i in range(len(path)-1):
        x, y = path[i]
        next_x, next_y = path[i+1]
        if next_y < y:
            path_grid[y, x] = "↑"
        elif next_y > y:
            path_grid[y, x] = "↓"
        elif next_x > x:
            path_grid[y, x] = "→"
        elif next_x < x:
            path_grid[y, x] = "←"
    
    start_y, start_x = path[0]
    target_y, target_x = target_pos
    path_grid[start_y, start_x] = "S"
    path_grid[target_y, target_x] = "★"
    
    plt.figure(figsize=(6, 6))
    sns.heatmap(np.zeros((grid_size, grid_size)), 
                annot=path_grid, 
                fmt="", 
                cbar=False, 
                cmap="Blues",
                linewidths=0.5,
                linecolor='gray')
    plt.title("Optimal Path Trajectory")
    plt.xlabel("X-axis (Width)")
    plt.ylabel("Y-axis (Height)")
    plt.show()

def plot_state_value_histogram(Q):
    """
    Plots a histogram of the state values.
    """
    state_values = np.max(Q, axis=(2, 3))  # Take max Q-value per state
    plt.figure(figsize=(8, 5))
    plt.hist(state_values.flatten(), bins=20, color="blue", alpha=0.7, edgecolor="black")
    plt.title("State Value Histogram")
    plt.xlabel("State Value (Max Q-value)")
    plt.ylabel("Frequency")
    plt.show()

def plot_reward_heatmap(Q, grid_size):
    """
    Plots a heatmap of the average rewards derived from the Q-table.
    """
    reward_grid = np.zeros((grid_size, grid_size))
    
    for x in range(grid_size):
        for y in range(grid_size):
            reward_grid[y, x] = np.mean(np.max(Q[x, y], axis=1))  
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(reward_grid.T, annot=True, fmt=".1f", cmap="YlGnBu", cbar=True)
    plt.title("Reward Heatmap")
    plt.xlabel("X-axis (Width)")
    plt.ylabel("Y-axis (Height)")
    plt.show()



def main():
    # Create environment (disable rendering during training for speed)
    env = DungeonMazeEnv(render_mode=None, grid_size=10)

    # Train Q-learning using a fixed seed for consistent maze generation.
    Q, convergence_speeds = q_learning(env, num_episodes=2000, alpha=0.1, gamma=0.99, epsilon=0.1)

    # Now switch to human rendering and evaluate the learned policy.
    env.render_mode = "human"
    obs, _ = env.reset(seed=2)
    done = False
    truncated = False
    total_reward = 0

    # Record the path (positions) and the directions (actions) taken by the agent.
    path = [obs["robot_position"].tolist()]
    actions_taken = []  # To record the name of each action

    while not done and not truncated:
        state_x, state_y, state_d = get_state(obs)
        action = np.argmax(Q[state_x, state_y, state_d, :])
        # Record the action using the Actions enum's name
        actions_taken.append(Actions(action).name)

        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        path.append(obs["robot_position"].tolist())

    print(f"Final episode reward: {total_reward}")
    print("Path taken by the agent:")
    print(path)
    print("Actions taken by the agent:")
    print(actions_taken)

    if np.array_equal(obs["robot_position"], obs["target_position"]):
        print("Agent has reached the target!")



    # Plot visualizations
    plot_q_value_heatmap(Q, 10)
    plot_policy(path=path, grid_size=10, target_pos=env.target_position)
    plot_state_value_histogram(Q)
    plot_reward_heatmap(Q, 10)
    plot_convergence_speed(convergence_speeds)

    env.close()


if __name__ == "__main__":
    main()
