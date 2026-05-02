import numpy as np
import random
from enum import IntEnum

# Import your custom environment and objects
from envs.simple_dungeonworld_env import DungeonMazeEnv, Actions, Directions
from core.dungeonworld_objects import  Orc, Wingedbat, Lizard, Human, Halfling

import numpy as np
import random
from core.dungeonworld_objects import Wall  # Make sure to import Wall class

def is_wall(env, position):
    """Check if the given position contains a wall."""
    y, x = position  # Unpack position coordinates
    cell = env.maze.get_cell_item(y, x)
    # More robust wall checking that handles cases where Wall might not be imported
    if cell is None:
        return False
    return hasattr(cell, 'type') and cell.type == "wall"  # Alternative check

def populate_maze(env, num_objects=5, seed=None, races=None):
    """
    Randomly places entities into the MazeGrid (excluding start, target, and walls).
    Uses weighted probabilities for entity types and proper maze placement.
    """
    if seed is not None:
        random.seed(seed)
    
    # Define spawn probabilities for each entity type
    spawn_probs = {
        'orc': 0.3,
        'wingedbat': 0.2,
        'lizard': 0.2,
        'human': 0.2,
        'halfling': 0.1
    }
    
    # Find all empty positions
    empty_positions = []
    for y in range(env.grid_size):
        for x in range(env.grid_size):
            pos = (y, x)
            cell = env.maze.get_cell_item(y, x)

            # Check if position is valid (not wall, not start, not target)
            if (cell is None or not is_wall(env, pos)) and \
               not (y == 1 and x == 1) and \
               not (y == env.target_position[0] and x == env.target_position[1]):
                empty_positions.append(pos)

    if len(empty_positions) == 0:
        return []

    # Shuffle and select positions
    random.shuffle(empty_positions)
    selected_positions = empty_positions[:min(num_objects, len(empty_positions))]
    
    for position in selected_positions:
        y, x = position
        
        # Select random entity type according to probabilities
        entity_type = random.choices(
            list(spawn_probs.keys()),
            weights=list(spawn_probs.values())
        )[0]
        
        image_id = random.randint(0, 99)

        # Default stats
        stats = {}
        if races is not None and entity_type in races:
            subset = races[entity_type]
            if not subset.empty:
                stats = subset.sample(n=1).iloc[0].to_dict()

        # Create the entity
        if entity_type == 'orc':
            entity = Orc(pos=np.array([y, x]), image_id=image_id)
        elif entity_type == 'wingedbat':
            entity = Wingedbat(pos=np.array([y, x]), image_id=image_id)
        elif entity_type == 'lizard':
            entity = Lizard(pos=np.array([y, x]), image_id=image_id)
        elif entity_type == 'human':
            entity = Human(pos=np.array([y, x]), image_id=image_id)
        elif entity_type == 'halfling':
            entity = Halfling(pos=np.array([y, x]), image_id=image_id)

        # Attach stats if available
        entity.stats = stats
        
        # Add to maze
        env.maze.add_cell_item(y, x, entity)
        
    env.render()

def get_state(obs):
    """Convert observation to state tuple (x, y, direction)"""
    y, x = obs["robot_position"]
    d = obs["robot_direction"]
    return (x, y, d)

def q_learning(env, num_episodes=2000, max_steps=100, 
               alpha=0.1, gamma=0.99, epsilon=0.1):
    """Q-learning implementation with object awareness"""
    grid_size = env.grid_size
    n_actions = env.action_space.n
    Q = np.zeros((grid_size, grid_size, 4, n_actions))
    success_count = 0
    delta_history = []  # Track changes for convergence analysis

    for episode in range(num_episodes):
        obs, _ = env.reset(seed=2)
        # Populate maze with objects at start of each episode
        populate_maze(env, num_objects=random.randint(3, 7))
        
        state_x, state_y, state_d = get_state(obs)
        total_reward = 0
        done = False
        max_delta = 0  # Track maximum Q-value change in this episode

        for step in range(max_steps):
            # Epsilon-greedy action selection
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(Q[state_x, state_y, state_d, :])

            next_obs, reward, done, truncated, _ = env.step(action)
            next_x, next_y, next_d = get_state(next_obs)
            total_reward += reward

            # Store previous Q-value for change tracking
            old_q = Q[state_x, state_y, state_d, action]

            # Q-learning update
            best_next_a = np.argmax(Q[next_x, next_y, next_d, :]) if not done else 0
            td_target = reward + gamma * Q[next_x, next_y, next_d, best_next_a]
            Q[state_x, state_y, state_d, action] += alpha * (td_target - Q[state_x, state_y, state_d, action])

            # Track maximum change in this episode
            delta = abs(Q[state_x, state_y, state_d, action] - old_q)
            if delta > max_delta:
                max_delta = delta

            state_x, state_y, state_d = next_x, next_y, next_d
            if done or truncated:
                break

        delta_history.append(max_delta)
        
        if np.array_equal(next_obs["robot_position"], next_obs["target_position"]):
            success_count += 1

        if (episode + 1) % 500 == 0:
            success_rate = (success_count / (episode + 1)) * 100
            print(f"Episode {episode+1}/{num_episodes} | Reward: {total_reward} | Success Rate: {success_rate:.2f}%")

    return Q, delta_history

# ============== METRICS TRACKING FUNCTIONS ==============
def track_metrics(env, Q, delta_history, num_test_episodes=100):
    """Track additional performance metrics"""
    metrics = {
        'convergence_speed': [],
        'numerical_stability': [],
        'sensitivity_analysis': [],
        'policy_changes': 0
    }
    
    # Convergence speed analysis
    convergence_episode = len(delta_history)
    for i in range(1, len(delta_history)):
        if delta_history[i] < 0.01:  # Threshold for convergence
            convergence_episode = i
            break
    metrics['convergence_speed'].append(
        f"Converged after {convergence_episode} episodes (ΔQ < 0.01)"
    )
    
    # Numerical stability analysis
    q_min, q_max = np.min(Q), np.max(Q)
    q_mean, q_std = np.mean(Q), np.std(Q)
    metrics['numerical_stability'].extend([
        f"Q-value range: [{q_min:.2f}, {q_max:.2f}]",
        f"Q-value stats: mean={q_mean:.2f}, std={q_std:.2f}"
    ])
    
    # Sensitivity to initial values (simulated)
    initial_values_impact = q_std / q_mean if q_mean != 0 else 0
    metrics['sensitivity_analysis'].append(
        f"Sensitivity to initial values: {initial_values_impact:.2f}"
    )
    
    # Policy changes (estimated from Q-value changes)
    significant_changes = sum(1 for delta in delta_history if delta > 0.1)
    metrics['policy_changes'] = significant_changes
    
    return metrics

def print_metrics(metrics):
    """Print the collected metrics in a readable format"""
    print("\n=== ADDITIONAL PERFORMANCE METRICS ===")
    print("1. Convergence Speed:")
    for item in metrics['convergence_speed']:
        print(f"   - {item}")
    
    print("\n2. Numerical Stability:")
    for item in metrics['numerical_stability']:
        print(f"   - {item}")
    
    print("\n3. Sensitivity to Initial Values:")
    for item in metrics['sensitivity_analysis']:
        print(f"   - {item}")
    
    print(f"\n4. Policy Changes: {metrics['policy_changes']} significant policy updates")

# ============== VISUALIZATION FUNCTIONS ==============
import matplotlib.pyplot as plt
import seaborn as sns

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
    plt.show()

def plot_policy(path, grid_size, target_pos):
    """
    Visualizes only the optimal path trajectory using the final path data
    collected during evaluation.
    """
    # Convert path to grid representation
    path_grid = np.full((grid_size, grid_size), '', dtype=str)
    
    # Mark the path with arrows showing movement direction
    for i in range(len(path)-1):
        x, y = path[i]
        next_x, next_y = path[i+1]
        
        # Determine direction arrow
        if next_y < y:   # Up/North
            path_grid[y, x] = "↑"
        elif next_y > y: # Down/South
            path_grid[y, x] = "↓"
        elif next_x > x: # Right/East
            path_grid[y, x] = "→"
        elif next_x < x: # Left/West
            path_grid[y, x] = "←"
        else:            # No movement
            path_grid[y, x] = "•"
    
    # Mark start and target positions
    start_y, start_x = path[0]
    target_y, target_x = target_pos
    path_grid[start_y, start_x] = "S"
    path_grid[target_y, target_x] = "★"
    
    # Create visualization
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
    state_values = np.max(Q, axis=(2, 3))  # Take max Q-value per state

    plt.figure(figsize=(8, 5))
    plt.hist(state_values.flatten(), bins=20, color="blue", alpha=0.7, edgecolor="black")
    plt.title("State Value Histogram")
    plt.xlabel("State Value (Max Q-value)")
    plt.ylabel("Frequency")
    plt.show()

def plot_reward_heatmap(Q, grid_size):
    reward_grid = np.zeros((grid_size, grid_size))

    for x in range(grid_size):
        for y in range(grid_size):
            reward_grid[y, x] = np.mean(np.max(Q[x, y], axis=1))  # Avg reward from Q-table

    plt.figure(figsize=(8, 6))
    sns.heatmap(reward_grid.T, annot=True, fmt=".1f", cmap="YlGnBu", cbar=True)
    plt.title("Reward Heatmap")
    plt.xlabel("X-axis (Width)")
    plt.ylabel("Y-axis (Height)")
    plt.show()

def plot_convergence(delta_history):
    """Plot the convergence of Q-values over episodes"""
    plt.figure(figsize=(8, 5))
    plt.plot(delta_history, color='blue', linewidth=1)
    plt.title("Q-Learning Convergence")
    plt.xlabel("Episode")
    plt.ylabel("Maximum Q-value Change")
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    env = DungeonMazeEnv(render_mode=None, grid_size=10)
    Q, delta_history = q_learning(env)

    # Evaluation with rendering
    env.render_mode = "human"
    obs, _ = env.reset(seed=2)
    populate_maze(env, num_objects=7)  # Add objects for visualization
    done = False
    path = [obs["robot_position"].tolist()]
    actions_taken = []

    while not done:
        state_x, state_y, state_d = get_state(obs)
        action = np.argmax(Q[state_x, state_y, state_d, :])
        actions_taken.append(Actions(action).name)
        obs, _, done, _, _ = env.step(action)
        path.append(obs["robot_position"].tolist())

    print(f"Final path: {path}")
    print(f"Actions: {actions_taken}")
    if np.array_equal(obs["robot_position"], obs["target_position"]):
        print("Success!")

    # Plot visualizations
    plot_q_value_heatmap(Q, 10)
    plot_policy(path=path, 
                grid_size=10, 
                target_pos=env.target_position)
    plot_state_value_histogram(Q)
    plot_convergence(delta_history)
    plot_reward_heatmap(Q, 10)
    
    # Calculate and print additional metrics
    metrics = track_metrics(env, Q, delta_history)
    print_metrics(metrics)
    
    env.close()