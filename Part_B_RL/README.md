# Part B — Planning & Reinforcement Learning

Classical planning and model-free RL algorithms applied to the Dungeon Maze World environment.

## Setup

Requires Python 3.10 or above. Run from the `Part_B_RL/` directory.

```bash
pip install -r requirements.txt
```

## Files

| File | Algorithm | Description |
|---|---|---|
| `baseline_policies.py` | Random / All-Forward | Baseline rollouts: random action selection and always-forward policy |
| `policy_iteration.py` | Policy Iteration | Alternates policy evaluation and improvement to find the optimal policy |
| `value_iteration.py` | Value Iteration | Computes the optimal value function via Bellman backup updates |
| `monte_carlo.py` | Monte Carlo Control | Model-free learning from full episode returns with epsilon-greedy exploration |
| `temporal_difference.py` | Q-Learning (TD) | Temporal-difference Q-learning with convergence tracking and heatmap visualisation |

## Running

```bash
python baseline_policies.py
python policy_iteration.py
python value_iteration.py
python monte_carlo.py
python temporal_difference.py
```

## Environment

The base `DungeonMazeEnv` (in `envs/`) provides:

- **Action Space:** `{turn_left, turn_right, move_forwards}`
- **Observation:** robot (x,y), cardinal direction, 20×20 greyscale camera view, target (x,y)
- **Rewards:** −1 per step; −100 for crashing into a wall
- **Episode end:** reaching the target or crashing

Use `manual_control.py` to navigate the maze manually. See `tests.py` for environment usage examples.
