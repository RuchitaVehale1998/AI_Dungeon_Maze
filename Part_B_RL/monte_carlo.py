import numpy as np
import random
import matplotlib.pyplot as plt
import seaborn as sns
import pygame
from envs.simple_dungeonworld_env import DungeonMazeEnv, Actions
import copy

# Set grid size and parameters
SIZE = 10  
GAMMA = 0.99  # Discount factor
EPSILON = 0.1  # Exploration probability
NUM_EPISODES = 10  # Number of episodes per iteration
MAX_STEPS = 100  # Max steps per episode
MAX_ITERATIONS = 30  # Maximum iterations
CONVERGENCE_THRESHOLD = 1e-4  # Stop if policy difference < 5%

# Initialize environment
env = DungeonMazeEnv(render_mode=None, grid_size=SIZE)
env.reset(seed=2)

def is_wall(env, position):
    """Check if the given position contains a wall."""
    cell = env.maze.get_cell_item(*position)  
    return cell is not None and cell.type == "wall"

def create_environment_matrix(env):
    """Generate a matrix representation of the environment."""
    matrix = np.full((SIZE, SIZE), '0')
    for x in range(SIZE):
        for y in range(SIZE):
            if is_wall(env, (x, y)):
                matrix[y, x] = 'W'
    goal_pos = env.target_position  
    if goal_pos is not None and len(goal_pos) == 2:
        goal_x, goal_y = goal_pos
        matrix[goal_y, goal_x] = 'T'  # Mark target as 'T'
    return matrix

def epsilon_greedy_policy(Q, state, epsilon=EPSILON):
    state = (int(state[0]), int(state[1]))  
    if random.uniform(0, 1) < epsilon:
        return random.choice(list(Q[state].keys()))  # Randomly explore
    return max(Q[state], key=Q[state].get)  # Exploit the best known action

def rollout(env, Q, max_steps=MAX_STEPS):
    trajectory = []
    obs, _ = env.reset(seed=2)
    goal_pos = env.target_position
    total_reward = 0
    for _ in range(max_steps):
        rob_state = env.robot_position
        state = (int(obs["robot_position"][0]), int(obs["robot_position"][1]))
        action = epsilon_greedy_policy(Q, state)
        
        prev_position = env.robot_position  # Track previous position
        obs, reward, terminated, truncated, _ = env.step(Actions(action))
        
        # Check if the agent is stuck
        if np.array_equal(env.robot_position, prev_position):
            action = random.choice([Actions.turn_left.value, Actions.turn_right.value])
            obs, reward, terminated, truncated, _ = env.step(Actions(action))
        
        trajectory.append((state, action, reward))
        total_reward += reward
        if np.array_equal(obs["robot_position"], goal_pos):
            reward += 100
            terminated = True
            print("Target Reached!")
            break
        if terminated or truncated:
            break
    return trajectory

def compute_cumulative_reward(trajectory, gamma=GAMMA):
    """Compute cumulative discounted rewards."""
    G = 0
    rewards = []
    for _, _, reward in reversed(trajectory):
        G = reward + gamma * G
        rewards.insert(0, G)
    return rewards

def calculate_convergence_speed(Q, prev_Q):
    """
    Calculates convergence speed using the mean absolute difference 
    of the maximum Q-values for each state.
    """
    differences = []
    for state in Q:
        for action in Q[state]:
            prev_value = prev_Q.get(state, {}).get(action, 0)  # Default to 0 if missing
            differences.append(abs(Q[state][action] - prev_value))
    
    return np.mean(differences) if differences else 0  # Prevent division by zero

def analyze_learning_parameters(Q_history, initial_Q=None):
    """
    Analyze and print learning parameters:
    - Convergence speed
    - Numerical stability
    - Sensitivity to initial values
    - Policy changes
    """
    if not Q_history or len(Q_history) < 2:
        print("No Q-value history available for analysis")
        return
    
    print("\n" + "="*50)
    print("LEARNING PARAMETER ANALYSIS")
    print("="*50)
    
    # 1. Convergence Speed Analysis
    convergence_speeds = []
    for i in range(1, len(Q_history)):
        speed = calculate_convergence_speed(Q_history[i], Q_history[i-1])
        convergence_speeds.append(speed)
    
    print("\n📈 Convergence Speed Analysis:")
    print(f"Average convergence speed: {np.mean(convergence_speeds):.4f}")
    print(f"Final convergence speed: {convergence_speeds[-1]:.4f}")
    print(f"Max convergence speed: {np.max(convergence_speeds):.4f}")
    print(f"Min convergence speed: {np.min(convergence_speeds):.4f}")
    
    # 2. Numerical Stability Analysis
    print("\n🔢 Numerical Stability Analysis:")
    q_value_changes = []
    for i in range(1, len(Q_history)):
        changes = []
        for state in Q_history[i]:
            for action in Q_history[i][state]:
                changes.append(abs(Q_history[i][state][action] - Q_history[i-1][state][action]))
        q_value_changes.append(np.mean(changes))
    
    print(f"Average Q-value change per iteration: {np.mean(q_value_changes):.4f}")
    print(f"Max Q-value change in single iteration: {np.max(q_value_changes):.4f}")
    print(f"Q-value standard deviation across iterations: {np.std(q_value_changes):.4f}")
    
    # 3. Sensitivity to Initial Values
    if initial_Q:
        print("\n🎯 Sensitivity to Initial Values:")
        final_q = Q_history[-1]
        initial_diffs = []
        for state in final_q:
            for action in final_q[state]:
                initial_diff = abs(final_q[state][action] - initial_Q[state][action])
                initial_diffs.append(initial_diff)
        
        print(f"Average difference from initial Q-values: {np.mean(initial_diffs):.4f}")
        print(f"Max difference from initial Q-values: {np.max(initial_diffs):.4f}")
        initial_mean = np.mean([initial_Q[state][action] for state in initial_Q for action in initial_Q[state]])
        print(f"Percentage change from initial values: {np.mean(initial_diffs)/initial_mean:.2%}")
    else:
        print("\n🎯 No initial Q-values provided for sensitivity analysis")
    
    # 4. Policy Changes Analysis
    print("\n🔄 Policy Changes Analysis:")
    policy_changes = []
    for i in range(1, len(Q_history)):
        changes = 0
        total_states = 0
        for state in Q_history[i]:
            total_states += 1
            prev_best = max(Q_history[i-1][state].items(), key=lambda x: x[1])[0]
            curr_best = max(Q_history[i][state].items(), key=lambda x: x[1])[0]
            if prev_best != curr_best:
                changes += 1
        policy_changes.append(changes/total_states)
    
    print(f"Average policy change per iteration: {np.mean(policy_changes):.2%}")
    print(f"Total policy changes across all iterations: {sum(policy_changes)}")
    print(f"Final policy stability: {1-policy_changes[-1]:.2%}")

def generate_parameter_table(Q_history, initial_Q=None):
    """Generate a summary table of all parameters"""
    if len(Q_history) < 2:
        print("Not enough data to generate parameter table")
        return
    
    table_data = []
    
    # Convergence Speed row
    conv_speeds = [calculate_convergence_speed(Q_history[i], Q_history[i-1]) 
                  for i in range(1, len(Q_history))]
    table_data.append([
        "Convergence Speed",
        f"{np.mean(conv_speeds):.4f}",
        f"{np.min(conv_speeds):.4f}",
        f"{np.max(conv_speeds):.4f}",
        f"{conv_speeds[-1]:.4f}"
    ])
    
    # Numerical Stability row
    q_changes = []
    for i in range(1, len(Q_history)):
        changes = [abs(Q_history[i][state][action] - Q_history[i-1][state][action])
                  for state in Q_history[i] for action in Q_history[i][state]]
        q_changes.append(np.mean(changes))
    table_data.append([
        "Numerical Stability",
        f"{np.mean(q_changes):.4f}",
        f"{np.min(q_changes):.4f}",
        f"{np.max(q_changes):.4f}",
        f"{q_changes[-1]:.4f}"
    ])
    
    # Sensitivity to Initial Values row
    if initial_Q:
        diffs = [abs(Q_history[-1][state][action] - initial_Q[state][action])
                for state in Q_history[-1] for action in Q_history[-1][state]]
        init_mean = np.mean([initial_Q[state][action] 
                           for state in initial_Q for action in initial_Q[state]])
        table_data.append([
            "Sensitivity to Initial Values",
            f"{np.mean(diffs):.4f}",
            f"{np.min(diffs):.4f}",
            f"{np.max(diffs):.4f}",
            f"{np.mean(diffs)/init_mean:.2%}"
        ])
    else:
        table_data.append([
            "Sensitivity to Initial Values",
            "N/A", "N/A", "N/A", "N/A"
        ])
    
    # Policy Changes row
    policy_chgs = []
    for i in range(1, len(Q_history)):
        changes = sum(1 for state in Q_history[i]
                     if max(Q_history[i-1][state].items(), key=lambda x: x[1])[0] !=
                        max(Q_history[i][state].items(), key=lambda x: x[1])[0])
        policy_chgs.append(changes/len(Q_history[i]))
    table_data.append([
        "Policy Changes",
        f"{np.mean(policy_chgs):.2%}",
        f"{np.min(policy_chgs):.2%}",
        f"{np.max(policy_chgs):.2%}",
        f"{policy_chgs[-1]:.2%}"
    ])
    
    # Print the table
    print("\n" + "="*70)
    print("LEARNING PARAMETERS SUMMARY TABLE")
    print("="*70)
    print("{:<25} {:<12} {:<12} {:<12} {:<12}".format(
        "Parameter", "Avg", "Min", "Max", "Final"))
    print("-"*70)
    for row in table_data:
        print("{:<25} {:<12} {:<12} {:<12} {:<12}".format(*row))
    print("="*70)

def monte_carlo_learning():
    Q = {(x, y): {a.value: 0 for a in Actions} for x in range(SIZE) for y in range(SIZE)}
    initial_Q = copy.deepcopy(Q)  # Save initial Q-values for sensitivity analysis
    returns = {}
    alpha = 0.1
    delta = 0
    prev_Q = None
    convergence_speeds = []
    Q_history = [copy.deepcopy(Q)]  # Track Q-value history
    
    for iteration in range(MAX_ITERATIONS):
        print(f"\n🚀 Iteration {iteration + 1}/{MAX_ITERATIONS}")
        success_count = 0
        
        for episode in range(NUM_EPISODES):
            trajectory = rollout(env, Q)
            cumulative_rewards = compute_cumulative_reward(trajectory)
            visited = set()
            
            if any(np.array_equal(state, env.target_position) for state, _, _ in trajectory):
                success_count += 1
                
            for i, (state, action, _) in enumerate(trajectory):
                state = (int(state[0]), int(state[1]))
                action = int(action)
                if (state[0], state[1], action) not in visited:
                    visited.add((state[0], state[1], action))
                    if (state[0], state[1], action) not in returns:
                        returns[(state[0], state[1], action)] = []
                    returns[(state[0], state[1], action)].append(cumulative_rewards[i])
                    Q[state][action] += alpha * (np.mean(returns[(state[0], state[1], action)]) - Q[state][action])

        Q_history.append(copy.deepcopy(Q))  # Save current Q-values
        success_rate = (success_count / NUM_EPISODES) * 100
        print(f"Success Rate: {success_rate:.2f}%")
        
        if prev_Q is not None:
            convergence_speed = calculate_convergence_speed(Q, prev_Q)
            convergence_speeds.append(convergence_speed)
            print(f"Convergence Speed: {convergence_speed:.4f}")
        
        prev_Q = copy.deepcopy(Q)
        if delta < success_rate or success_rate > 80:
            print("✅ Converged! Stopping training.")
            break

    # Analyze and print parameters
    analyze_learning_parameters(Q_history, initial_Q)
    generate_parameter_table(Q_history, initial_Q)
    
    return Q, convergence_speeds, Q_history

def visualize_q_values(Q):
    q_values_matrix = np.zeros((SIZE, SIZE))
    for (x, y), values in Q.items():
        q_values_matrix[y, x] = max(values.values())
    plt.figure(figsize=(8, 6))
    sns.heatmap(q_values_matrix, annot=True, fmt=".2f", cmap="coolwarm", cbar=True)
    plt.title("Q-values Heatmap (Best Q per State)")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.show()

def visualize_reward_map(goal_position):
    """Visualize the reward map based on proximity to the goal."""
    reward_map = np.zeros((SIZE, SIZE))
    for x in range(SIZE):
        for y in range(SIZE):
            if is_wall(env, (x, y)):
                reward_map[y, x] = -np.inf  # Assign a very low reward for walls
            else:
                distance_to_goal = np.linalg.norm(np.array((x, y)) - np.array(goal_position))
                reward_map[y, x] = -distance_to_goal  # Negative reward based on distance to goal

    plt.figure(figsize=(8, 6))
    sns.heatmap(reward_map, annot=True, fmt=".2f", cmap="coolwarm", cbar=True)
    plt.title("Reward Map (Negative Distance to Goal)")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.show()

def simulate_final_path(Q):
    env.render_mode = "human"  # Ensure this is supported by your environment
    obs, _ = env.reset(seed=2)
    print("\n🏁 Running Final Simulation with Learned Policy:")
    
    for _ in range(MAX_STEPS):
        state = (int(obs["robot_position"][0]), int(obs["robot_position"][1]))
        best_action = max(Q[state], key=Q[state].get)
        
        # Step the environment
        obs, reward, terminated, truncated, _ = env.step(Actions(best_action))      
        
        # Handle Pygame events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
        
        # Render the environment
        env.render()  # Ensure this method is available in your environment
        
        if terminated or truncated:
            break
            
    print("🎯 Final Simulation Complete!")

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
    Visualizes only the optimal path trajectory using the final path data
    collected during evaluation.
    """
    path_grid = np.full((grid_size, grid_size), '', dtype=str)
    for i in range(len(path)-1):
        y, x = path[i]
        next_y, next_x = path[i+1]
        if next_y < y:
            path_grid[y, x] = "↑"
        elif next_y > y:
            path_grid[y, x] = "↓"
        elif next_x > x:
            path_grid[y, x] = "→"
        elif next_x < x: # Left/West
            path_grid[y, x] = "←"
        else:            # No movement
            path_grid[y, x] = "•"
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

if __name__ == "__main__":
    env_matrix = create_environment_matrix(env)
    print(env_matrix)

    # Run Monte Carlo Learning
    Q_values, convergence_speeds, Q_history = monte_carlo_learning()
    
    # Print Final Q-values
    print("\nFinal Q-values:")
    for state, actions in Q_values.items():
        print(f"State {state}: {actions}")

    # Visualize Q-values heatmap
    visualize_q_values(Q_values)

    # Visualize the reward map
    goal_position = env.target_position
    visualize_reward_map(goal_position)

    # Simulate final path and extract trajectory
    trajectory = rollout(env, Q_values)
    path = [(state[1], state[0]) for state, _, _ in trajectory]  # Convert (x, y) to (y, x) for plotting

    # Plot the optimal trajectory
    if path:
        plot_policy(path, SIZE, (goal_position[1], goal_position[0]))  # Convert target to (y, x)

    # Plot convergence speed
    if convergence_speeds:
        plot_convergence_speed(convergence_speeds)

    # Simulate final learned policy in environment
    simulate_final_path(Q_values)