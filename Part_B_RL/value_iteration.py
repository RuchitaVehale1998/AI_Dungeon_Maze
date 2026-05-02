import numpy as np
from envs.simple_dungeonworld_env import DungeonMazeEnv, Actions, Directions
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# ========== IMPORTANT PARAMETERS ==========
GRID_SIZE = 8                  # Size of the maze grid (8x8)
DISCOUNT_FACTOR = 0.99         # Gamma - discount factor for future rewards (changed from 1.0)
SEED = 124                     # Random seed for reproducibility
MAX_ITERATIONS = 1000          # Max iterations for value iteration
CONVERGENCE_THRESHOLD = 1e-4   # Theta - convergence threshold
# ==========================================

class ValueIterationSolver:
    def __init__(self, grid_size=GRID_SIZE, discount_factor=DISCOUNT_FACTOR, seed=SEED):
        print("Initializing Value Iteration Solver...")
        print(f"Grid Size: {grid_size}, Discount Factor: {discount_factor}, Seed: {seed}")
        
        self.env = DungeonMazeEnv(render_mode=None, grid_size=grid_size)
        self.env.reset(seed=seed)
        
        self.grid_size = grid_size
        self.gamma = discount_factor
        self.seed = seed
        self.target_pos = np.array([grid_size-2, grid_size-2])
        
        # Diagnostic tracking
        self.success_rates = []
        self.stability_metrics = {
            'max_value_change': [],
            'gradient_magnitudes': [],
            'value_oscillations': []
        }
        
        # State space (position x direction)
        self.positions = [(x, y) for x in range(grid_size) for y in range(grid_size)]
        self.directions = [Directions.north, Directions.east, Directions.south, Directions.west]
        self.actions = [Actions.turn_left, Actions.turn_right, Actions.move_forwards]
        
        print("Identifying walls in the maze...")
        self.walls = self._identify_walls()
        print(f"Found {len(self.walls)} wall positions")
        
        print("Building transition model...")
        self.transition_model = self._build_transition_model()
        print("Transition model complete")
    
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
            return 10  # Increased reward for reaching target
        if action == Actions.move_forwards and pos == next_pos and pos not in self.walls:
            return -10  # Reduced penalty for bumping
        return -1  # Standard step penalty
    
    def initialize_value_table(self, initialization="zeros"):
        """Initialize value table with different methods"""
        print(f"Initializing value table with {initialization}...")
        if initialization == "zeros":
            return {state: 0 for state in self._get_all_states()}
        elif initialization == "random":
            return {state: np.random.uniform(-1, 1) for state in self._get_all_states()}
        else:
            raise ValueError(f"Unknown initialization method: {initialization}")
    
    def _get_all_states(self):
        return [(pos, dir) for pos in self.positions for dir in self.directions]
    
    def _track_stability_metrics(self, old_table, new_table, value_changes):
        """Track metrics for numerical stability analysis"""
        # Max value change in this iteration
        self.stability_metrics['max_value_change'].append(np.max(value_changes))
        
        # Gradient magnitude (average change)
        self.stability_metrics['gradient_magnitudes'].append(np.mean(value_changes))
        
        # Detect oscillations (sign changes in updates)
        if len(self.stability_metrics['max_value_change']) > 1:
            current_delta = self.stability_metrics['max_value_change'][-1]
            prev_delta = self.stability_metrics['max_value_change'][-2]
            if (current_delta > prev_delta) and (len(self.stability_metrics['max_value_change']) > 2):
                self.stability_metrics['value_oscillations'].append(1)
            else:
                self.stability_metrics['value_oscillations'].append(0)
    
    def run_value_iteration(self, theta=CONVERGENCE_THRESHOLD, max_iterations=MAX_ITERATIONS):
        print("\n===== Starting Value Iteration =====")
        value_table = self.initialize_value_table()
        initial_values = np.array(list(value_table.values()))  # Save for sensitivity analysis
        convergence_history = []
        
        for i in tqdm(range(max_iterations), desc="Value Iteration"):
            delta = 0
            new_value_table = {}
            value_changes = []
            
            for state in value_table:
                pos, dir = state
                if np.array_equal(pos, self.target_pos):
                    new_value_table[state] = 0
                    continue
                
                max_value = -float('inf')
                for action in self.actions:
                    action_value = 0
                    for (next_state, prob) in self.transition_model[(state, action)]:
                        reward = self.get_reward(state, action, next_state)
                        action_value += prob * (reward + self.gamma * value_table[next_state])
                    if action_value > max_value:
                        max_value = action_value
                
                value_change = abs(value_table[state] - max_value)
                delta = max(delta, value_change)
                new_value_table[state] = max_value
                value_changes.append(value_change)
            
            # Track stability metrics
            self._track_stability_metrics(value_table, new_value_table, value_changes)
            
            value_table = new_value_table
            convergence_history.append(delta)
            
            if delta < theta:
                print(f"\nValue Iteration converged after {i+1} iterations with delta {delta:.6f}")
                break
        
        # Store final results
        self.value_table = value_table
        self.convergence_history = convergence_history
        
        # Run diagnostics if we actually converged
        if delta < theta:
            self.print_diagnostics(initial_values)
            self.plot_convergence_speed()
        else:
            print("\nWARNING: Value iteration did not converge within max iterations!")
            print(f"Final delta: {delta:.6f} (threshold: {theta:.6f})")
        
        return value_table, convergence_history
    
    def print_diagnostics(self, initial_values):
        """Print comprehensive diagnostic information"""
        print("\n=== VALUE ITERATION DIAGNOSTICS ===")
        print("="*50)
        
        # Convergence information
        conv_iter = len(self.convergence_history)
        final_delta = self.convergence_history[-1]
        print(f"\nCONVERGENCE SPEED:")
        print(f"{'Converged at iteration:':<30} {conv_iter}")
        print(f"{'Final delta:':<30} {final_delta:.6f}")
        print(f"{'Convergence threshold:':<30} {CONVERGENCE_THRESHOLD:.6f}")
        print(f"{'Max delta during process:':<30} {max(self.convergence_history):.6f}")
        print(f"{'Min delta during process:':<30} {min(self.convergence_history):.6f}")
        
        # Numerical stability metrics
        print("\nNUMERICAL STABILITY:")
        print(f"{'Max value change:':<30} {np.max(self.stability_metrics['max_value_change']):.6f}")
        print(f"{'Average gradient:':<30} {np.mean(self.stability_metrics['gradient_magnitudes']):.6f}")
        if len(self.stability_metrics['value_oscillations']) > 0:
            osc_rate = np.mean(self.stability_metrics['value_oscillations'])
            print(f"{'Oscillation frequency:':<30} {osc_rate:.2%}")
        
        # Initial value sensitivity (with proper handling)
        final_values = np.array(list(self.value_table.values()))
        with np.errstate(divide='ignore', invalid='ignore'):
            sensitivity = np.abs(final_values - initial_values) / (np.abs(initial_values) + 1e-10)
            sensitivity = np.nan_to_num(sensitivity, nan=0.0, posinf=0.0, neginf=0.0)
        
        print("\nVALUE SENSITIVITY:")
        print(f"{'Max relative change:':<30} {np.max(sensitivity):.4f}x")
        print(f"{'Median change:':<30} {np.median(sensitivity):.4f}x")
        print(f"{'Mean change:':<30} {np.mean(sensitivity):.4f}x")
        print(f"{'Min change:':<30} {np.min(sensitivity):.4f}x")
        
        # Value range analysis
        print("\nVALUE RANGE ANALYSIS:")
        print(f"{'Minimum final value:':<30} {np.min(final_values):.4f}")
        print(f"{'Maximum final value:':<30} {np.max(final_values):.4f}")
        print(f"{'Value range:':<30} {np.ptp(final_values):.4f}")
        
        # Success rate if available
        if self.success_rates:
            print("\nSUCCESS RATE:")
            print(f"{'Success rate:':<30} {np.mean(self.success_rates):.2%}")
        
        print("="*50)
    
    def plot_convergence_speed(self):
        """Enhanced convergence plot with proper scaling"""
        plt.figure(figsize=(12, 6))
        
        # Only plot meaningful deltas
        conv_history = [x for x in self.convergence_history if x > 1e-10]
        
        if len(conv_history) > 0:
            plt.plot(conv_history, 'b-', marker='o', markersize=4)
            plt.axhline(y=CONVERGENCE_THRESHOLD, color='r', linestyle='--',
                       label=f'Threshold ({CONVERGENCE_THRESHOLD:.0e})')
            
            plt.yscale('log')
            plt.title(f'Value Iteration Convergence\n(Final Δ={conv_history[-1]:.2e}, Iterations={len(self.convergence_history)})')
            plt.xlabel('Iteration')
            plt.ylabel('Max Value Change (Delta)')
            plt.grid(True, which="both", ls="--", alpha=0.5)
            plt.legend()
            
            # Annotate max delta if different from first point
            if len(conv_history) > 1:
                max_delta_idx = np.argmax(conv_history)
                if max_delta_idx != 0:
                    plt.annotate(f'Max Δ={conv_history[max_delta_idx]:.2e}',
                                xy=(max_delta_idx, conv_history[max_delta_idx]),
                                xytext=(10, 10), textcoords='offset points',
                                bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.5),
                                arrowprops=dict(arrowstyle='->'))
        else:
            plt.text(0.5, 0.5, 'No meaningful convergence data to plot',
                    ha='center', va='center', transform=plt.gca().transAxes)
            plt.title('Value Iteration Convergence')
        
        plt.tight_layout()
        plt.show()
    
    def extract_policy(self, value_table):
        print("\nExtracting policy from value table...")
        policy = {}
        
        for state in value_table:
            pos, dir = state
            if np.array_equal(pos, self.target_pos):
                policy[state] = Actions.move_forwards
                continue
            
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
            
            policy[state] = best_action
        
        return policy
    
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
        
        # Update success rate (1 if reached target, 0 otherwise)
        success = 1 if np.array_equal(obs["robot_position"], self.target_pos) else 0
        self.success_rates.append(success)
        
        return total_reward, steps, path

def plot_value_heatmap(value_table, grid_size):
    """Plot a heatmap of state values (averaged across directions)"""
    value_grid = np.zeros((grid_size, grid_size))
    
    # Average values across directions for each position
    for x in range(grid_size):
        for y in range(grid_size):
            states = [((x, y), dir) for dir in [Directions.north, Directions.east, Directions.south, Directions.west]]
            values = [value_table[state] for state in states if state in value_table]
            if values:
                value_grid[y, x] = np.mean(values)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(value_grid, annot=True, fmt='.1f', cmap="YlGnBu", 
               cbar_kws={'label': 'Value'}, annot_kws={"fontsize": 8})
    plt.title("State Value Heatmap (Averaged Across Directions)", fontsize=14)
    plt.xlabel("X position", fontsize=12)
    plt.ylabel("Y position", fontsize=12)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()

def plot_reward_heatmap(solver, grid_size):
    """Plot reward heatmap with optimal path highlighted"""
    reward_grid = np.zeros((grid_size, grid_size))
    
    # Fill with base rewards
    for x in range(grid_size):
        for y in range(grid_size):
            state = ((x, y), Directions.north)
            reward_grid[y, x] = solver.get_reward(state, Actions.move_forwards, state)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(reward_grid, annot=True, fmt='.1f', cmap="coolwarm", 
               cbar_kws={'label': 'Reward'}, annot_kws={"fontsize": 8})
    plt.title("Reward Heatmap", fontsize=14)
    plt.xlabel("X position", fontsize=12)
    plt.ylabel("Y position", fontsize=12)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()

def plot_trajectory_value_heatmap(value_table, path, grid_size):
    """Plot state values only for the optimal path"""
    value_grid = np.full((grid_size, grid_size), np.nan)
    
    for position in path:
        x, y = position
        states_at_position = [s for s in value_table.keys() if s[0] == (x, y)]
        if states_at_position:
            avg_value = np.mean([value_table[s] for s in states_at_position])
            value_grid[y, x] = avg_value
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(value_grid, annot=True, fmt=".1f", cmap="viridis", cbar=True,
               mask=np.isnan(value_grid), annot_kws={"fontsize": 8})
    plt.title("State Values Along Optimal Path", fontsize=14)
    plt.xlabel("X Position", fontsize=12)
    plt.ylabel("Y Position", fontsize=12)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    print("=== Value Iteration Algorithm ===")
    solver = ValueIterationSolver(grid_size=GRID_SIZE, discount_factor=DISCOUNT_FACTOR, seed=SEED)
    value_table, convergence_history = solver.run_value_iteration()
    policy = solver.extract_policy(value_table)
    
    # Run simulation to get path
    total_reward, steps, path = solver.simulate_policy(policy, render_mode='human')
    
    # Plot visualizations
    plot_value_heatmap(value_table, GRID_SIZE)
    plot_reward_heatmap(solver, GRID_SIZE)
    plot_trajectory_value_heatmap(value_table, path, GRID_SIZE)