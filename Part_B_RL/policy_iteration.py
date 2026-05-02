import numpy as np
from envs.simple_dungeonworld_env import DungeonMazeEnv, Actions, Directions
import matplotlib.pyplot as plt
import seaborn as sns

# ========== IMPORTANT PARAMETERS ==========
GRID_SIZE = 8                  # Size of the maze grid (8x8)
DISCOUNT_FACTOR = 1.0          # Gamma - discount factor for future rewards
SEED = 124                     # Random seed for reproducibility
MAX_POLICY_ITERATIONS = 100    # Max outer iterations for policy iteration
MAX_EVAL_ITERATIONS = 1000     # Max iterations for policy evaluation
CONVERGENCE_THRESHOLD = 1e-4   # Theta - convergence threshold
# ==========================================

class PolicyIterationSolver:
    def __init__(self, grid_size=GRID_SIZE, discount_factor=DISCOUNT_FACTOR, seed=SEED):
        print("Initializing Policy Iteration Solver...")
        print(f"Grid Size: {grid_size}, Discount Factor: {discount_factor}, Seed: {seed}")
        
        self.env = DungeonMazeEnv(render_mode=None, grid_size=grid_size)
        self.env.reset(seed=seed)
        
        self.grid_size = grid_size
        self.gamma = discount_factor
        self.seed = seed
        
        # State space (position x direction)
        self.positions = [(x, y) for x in range(grid_size) for y in range(grid_size)]
        self.directions = [Directions.north, Directions.east, Directions.south, Directions.west]
        self.actions = [Actions.turn_left, Actions.turn_right, Actions.move_forwards]
        self.target_pos = np.array([grid_size-2, grid_size-2])
        
        print("Identifying walls in the maze...")
        self.walls = self._identify_walls()
        print(f"Found {len(self.walls)} wall positions")
        
        print("Building transition model...")
        self.transition_model = self._build_transition_model()
        print("Transition model complete")
        
        # For diagnostics
        self.value_history = []
        self.stability_metrics = {
            'max_value_change': [],
            'value_oscillations': [],
            'gradient_magnitudes': []
        }
        self.success_rates = []

    def _identify_walls(self):
        walls = set()
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                cell = self.env.maze.get_cell_item(x, y)
                if cell is not None and not cell.can_overlap():
                    walls.add((x, y))
        return walls
    
    def _build_transition_model(self):
        transition_model = {}
        direction_vectors = [
            np.array((0, -1)),  # north
            np.array((1, 0)),   # east
            np.array((0, 1)),   # south
            np.array((-1, 0))   # west
        ]
        
        for pos in self.positions:
            for direction in self.directions:
                state = (pos, direction)
                for action in self.actions:
                    transitions = []
                    new_dir = direction
                    new_pos = pos
                    
                    if action == Actions.turn_left:
                        new_dir = (direction - 1) % 4
                    elif action == Actions.turn_right:
                        new_dir = (direction + 1) % 4
                    elif action == Actions.move_forwards:
                        forward_pos = tuple(np.array(pos) + direction_vectors[direction])
                        if forward_pos not in self.walls and all(0 <= p < self.grid_size for p in forward_pos):
                            new_pos = forward_pos
                    
                    transitions.append(((new_pos, new_dir), 1.0))
                    transition_model[(state, action)] = transitions
        return transition_model
    
    def get_reward(self, state, action, next_state):
        pos, _ = state
        next_pos, _ = next_state
        
        if np.array_equal(next_pos, self.target_pos):
            return 0
        if action == Actions.move_forwards and pos == next_pos and pos not in self.walls:
            return -100
        return -1
    
    def initialize_value_table(self, initialization='zero'):
        """Initialize value table with different methods"""
        print(f"Initializing value table with {initialization} values...")
        if initialization == 'zero':
            return {state: 0 for state in self._get_all_states()}
        elif initialization == 'random':
            return {state: np.random.uniform(-1, 1) for state in self._get_all_states()}
        elif initialization == 'optimistic':
            return {state: 10.0 for state in self._get_all_states()}
        else:
            raise ValueError(f"Unknown initialization: {initialization}")
    
    def initialize_random_policy(self):
        print("Generating random initial policy...")
        return {state: np.random.choice(self.actions) for state in self._get_all_states()}
    
    def _get_all_states(self):
        return [(pos, dir) for pos in self.positions for dir in self.directions]
    
    def evaluate_policy_success(self, policy, num_episodes=20):
        """Evaluate the current policy's success rate"""
        successes = 0
        for _ in range(num_episodes):
            env = DungeonMazeEnv(render_mode=None, grid_size=self.grid_size)
            obs, _ = env.reset(seed=self.seed + _)  # Different seed for each trial
            terminated = False
            steps = 0
            
            while not terminated and steps < 100:
                state = (tuple(obs['robot_position']), obs['robot_direction'])
                action = policy[state]
                obs, _, terminated, _, _ = env.step(action)
                if np.array_equal(obs['robot_position'], self.target_pos):
                    successes += 1
                    break
                steps += 1
            env.close()
        success_rate = successes / num_episodes
        self.success_rates.append(success_rate)
        return success_rate
    
    def policy_improvement(self, value_table, policy):
        print("\nStarting Policy Improvement...")
        policy_stable = True
        new_policy = {}
        changed = 0
        
        for state in value_table:
            pos, dir = state
            if np.array_equal(pos, self.target_pos):
                new_policy[state] = Actions.move_forwards
                continue
            
            old_action = policy[state]
            best_action = None
            best_value = -float('inf')
            
            for action in self.actions:
                action_value = 0
                for (next_state, prob) in self.transition_model[(state, action)]:
                    reward = self.get_reward(state, action, next_state)
                    action_value += prob * (reward + self.gamma * value_table[next_state])
                
                if action_value > best_value:
                    best_value = action_value
                    best_action = action
            
            new_policy[state] = best_action
            if best_action != old_action:
                policy_stable = False
                changed += 1
        
        print(f"Policy Improvement: Changed {changed} actions")
        return new_policy, policy_stable
    
    def policy_evaluation_with_tracking(self, policy, value_table, theta=CONVERGENCE_THRESHOLD, max_iterations=MAX_EVAL_ITERATIONS):
        print("\nStarting Policy Evaluation...")
        iteration = 0
        iteration_deltas = []  # To store max delta for each iteration
        
        while True:
            delta = 0
            new_value_table = value_table.copy()
            
            for state in value_table:
                pos, dir = state
                if np.array_equal(pos, self.target_pos):
                    continue
                
                action = policy[state]
                new_value = 0
                for (next_state, prob) in self.transition_model[(state, action)]:
                    reward = self.get_reward(state, action, next_state)
                    new_value += prob * (reward + self.gamma * value_table[next_state])
                
                # Clip values to prevent explosion
                new_value = np.clip(new_value, -1e6, 1e6)
                delta = max(delta, abs(value_table[state] - new_value))
                new_value_table[state] = new_value
            
            iteration_deltas.append(delta)
            value_table = new_value_table
            iteration += 1
            
            if delta < theta:
                print(f"Policy Evaluation converged after {iteration} iterations with delta {delta:.6f}")
                break
            if iteration >= max_iterations:
                print(f"Policy Evaluation stopped after reaching max iterations {max_iterations}")
                break
        
        return value_table, iteration_deltas
    
    def run_policy_iteration(self, max_iterations=MAX_POLICY_ITERATIONS):
        print("\n===== Starting Policy Iteration =====")
        self.value_table = self.initialize_value_table()  # Store as instance variable
        initial_values = np.array(list(self.value_table.values()))
        policy = self.initialize_random_policy()
        
        total_eval_iterations = 0
        total_improvement_steps = 0
        convergence_data = []
        
        # Evaluate initial policy
        success_rate = self.evaluate_policy_success(policy)
        print(f"Initial Policy Success Rate: {success_rate:.1%}")
        
        for i in range(max_iterations):
            print(f"\n=== Policy Iteration Step {i+1} ===")
            
            # Track values before update
            current_values = np.array(list(self.value_table.values()))
            self.value_history.append(current_values.copy())
            
            # Policy Evaluation with value clipping
            self.value_table, iteration_deltas = self.policy_evaluation_with_tracking(policy, self.value_table)
            convergence_data.extend(iteration_deltas)
            total_eval_iterations += len(self.value_table)
            
            # Policy Improvement
            policy, stable = self.policy_improvement(self.value_table, policy)
            total_improvement_steps += 1
            
            # Track stability metrics with safeguards
            new_values = np.array(list(self.value_table.values()))
            if i > 0:
                value_deltas = np.abs(new_values - current_values)
                self.stability_metrics['max_value_change'].append(np.max(value_deltas))
                self.stability_metrics['gradient_magnitudes'].append(np.linalg.norm(new_values - current_values))
                
                if i > 1:
                    sign_changes = np.sum(
                        np.sign(new_values - current_values) != 
                        np.sign(current_values - self.value_history[-2])
                    )
                    self.stability_metrics['value_oscillations'].append(
                        sign_changes / len(new_values))
            
            # Evaluate new policy
            success_rate = self.evaluate_policy_success(policy)
            print(f"Policy Success Rate: {success_rate:.1%}")
            
            if stable:
                print(f"\nPolicy converged after {i+1} iterations!")
                print(f"Total evaluation iterations: {total_eval_iterations}")
                print(f"Total improvement steps: {total_improvement_steps}")
                break
        
        # Print diagnostics
        self.print_diagnostics(initial_values)
        
        # Plot convergence
        self.plot_convergence_speed(convergence_data)
        
        return policy, self.value_table, convergence_data

    def print_diagnostics(self, initial_values):
        """Print all diagnostic information"""
        print("\n=== DIAGNOSTICS ===")
        
        # Success rate analysis
        print("\nSuccess Rate Analysis:")
        print(f"Initial: {self.success_rates[0]:.1%}")
        print(f"Final: {self.success_rates[-1]:.1%}")
        print(f"Improvement: {self.success_rates[-1]-self.success_rates[0]:+.1%}")
        
        # Numerical stability
        print("\nNumerical Stability:")
        print(f"Max Value Change: {np.max(self.stability_metrics['max_value_change']):.4f}")
        print(f"Avg Gradient Magnitude: {np.mean(self.stability_metrics['gradient_magnitudes']):.4f}")
        if len(self.stability_metrics['value_oscillations']) > 0:
            print(f"Oscillation Frequency: {np.mean(self.stability_metrics['value_oscillations']):.1%}")
        
        # Initial value sensitivity
        final_values = np.array(list(self.value_table.values()))
        sensitivity = np.abs(final_values - initial_values) / (np.abs(initial_values) + 1e-10)
        print("\nInitial Value Sensitivity:")
        print(f"Max Relative Change: {np.max(sensitivity):.2f}x")
        print(f"Median Change: {np.median(sensitivity):.2f}x")
        
        # Identify most sensitive states
        if np.max(sensitivity) > 1:
            top_sensitive = np.argsort(-sensitivity)[:3]
            print("\nMost Sensitive States:")
            states = list(self.value_table.keys())
            for idx in top_sensitive:
                state = states[idx]
                print(f"State {state}: {initial_values[idx]:.2f} -> {final_values[idx]:.2f} ({sensitivity[idx]:.2f}x change)")

    def plot_convergence_speed(self, convergence_data):
        plt.figure(figsize=(10, 6))
        plt.plot(convergence_data, marker='o', linestyle='-')
        plt.yscale('log')
        plt.title('Policy Iteration Convergence Speed')
        plt.xlabel('Evaluation Iteration')
        plt.ylabel('Max Value Change (Delta)')
        plt.grid(True)
        plt.show()
    
    def simulate_policy(self, policy, render_mode='human'):
        print("\nSimulating policy...")
        env = DungeonMazeEnv(render_mode=render_mode, grid_size=self.grid_size)
        obs, _ = env.reset(seed=self.seed)
        terminated = False
        total_reward = 0
        steps = 0
        path = [obs["robot_position"].tolist()]
        
        while not terminated and steps < 100:
            state = (tuple(obs['robot_position']), obs['robot_direction'])
            action = policy[state]
            obs, reward, terminated, _, _ = env.step(action)
            total_reward += reward
            steps += 1
            path.append(obs["robot_position"].tolist())
        
        env.close()
        print(f"Simulation complete! Total reward: {total_reward}, Steps: {steps}")
        return total_reward, steps, path

def plot_trajectory(path, grid_size):
    """Plot the path as a connected line with start/end markers"""
    plt.figure(figsize=(8, 8))
    x_coords = [p[0] for p in path]
    y_coords = [p[1] for p in path]
    
    plt.plot(x_coords, y_coords, marker='o', color='b', markersize=6, linestyle='-', linewidth=2, label='Trajectory')
    plt.plot(x_coords[0], y_coords[0], marker='o', color='g', markersize=10, label='Start')
    plt.plot(x_coords[-1], y_coords[-1], marker='x', color='r', markersize=10, label='End')
    plt.plot(grid_size-2, grid_size-2, marker='*', color='purple', markersize=12, label='Target')
    
    plt.xlim(0, grid_size - 1)
    plt.ylim(0, grid_size - 1)
    plt.title("Agent's Trajectory Path")
    plt.xlabel("X Position")
    plt.ylabel("Y Position")
    plt.gca().invert_yaxis()
    plt.grid(True)
    plt.legend()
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
    plt.title("Optimal Path Movement Directions")
    plt.xlabel("X Position")
    plt.ylabel("Y Position")
    plt.show()

def plot_reward_heatmap(solver, policy, grid_size):
    """Plot reward heatmap with optimal path highlighted"""
    # Create reward grid
    reward_grid = np.zeros((grid_size, grid_size))
    
    # Fill with base rewards
    for x in range(grid_size):
        for y in range(grid_size):
            state = ((x, y), Directions.north)  # Direction doesn't matter for reward
            reward_grid[x, y] = solver.get_reward(state, Actions.move_forwards, state)

    # Get optimal path
    _, _, path = solver.simulate_policy(policy, render_mode=None)
    
    # Create mask for optimal path
    path_mask = np.zeros_like(reward_grid, dtype=bool)
    for (x, y) in path:
        path_mask[x, y] = True

    # Plot
    plt.figure(figsize=(10, 8))
    ax = sns.heatmap(reward_grid.T, annot=True, fmt=".1f", cmap="YlGnBu", 
                    cbar=True, mask=~path_mask)
    
    # Overlay the path with different style
    sns.heatmap(reward_grid.T, annot=True, fmt=".1f", cmap="Reds", 
               cbar=False, mask=path_mask, ax=ax)
    
    plt.title("Reward Heatmap with Optimal Path (Red)")
    plt.xlabel("X Position")
    plt.ylabel("Y Position")
    plt.show()

def plot_trajectory_value_heatmap(value_table, path, grid_size):
    """Plot a heatmap of state values only for the optimal path"""
    # Create grid for values (initialize with NaN)
    value_grid = np.full((grid_size, grid_size), np.nan)
    
    # Mark values along the path
    for position in path:
        x, y = position
        # Find all states at this position (across all directions)
        states_at_position = [s for s in value_table.keys() if s[0] == (x, y)]
        if states_at_position:
            # Average value across all directions at this position
            avg_value = np.mean([value_table[s] for s in states_at_position])
            value_grid[y, x] = avg_value  # Using (y,x) for proper orientation
    
    # Plot
    plt.figure(figsize=(8, 6))
    sns.heatmap(value_grid, annot=True, fmt=".1f", cmap="YlGnBu", cbar=True,
               mask=np.isnan(value_grid))
    plt.title("State Values Along Optimal Path")
    plt.xlabel("X Position")
    plt.ylabel("Y Position")
    plt.show()

if __name__ == "__main__":
    solver = PolicyIterationSolver(grid_size=GRID_SIZE, discount_factor=DISCOUNT_FACTOR, seed=SEED)
    policy, value_table, convergence_data = solver.run_policy_iteration()
    
    # Run simulation once to get path
    total_reward, steps, path = solver.simulate_policy(policy, render_mode='human')
    
    # Convert path to (y,x) format for plot_policy
    yx_path = [(p[1], p[0]) for p in path]  # Convert from (x,y) to (y,x)
    target_pos = (GRID_SIZE-2, GRID_SIZE-2)  # Target position in (y,x)
    
    # Plot visualizations
    plot_trajectory(path, GRID_SIZE)
    plot_policy(yx_path, GRID_SIZE, target_pos)
    plot_reward_heatmap(solver, policy, GRID_SIZE)
    plot_trajectory_value_heatmap(value_table, path, GRID_SIZE)