# AI Dungeon Maze World

A reinforcement learning and machine learning project built around a custom dungeon maze environment. The agent (a robot) navigates a randomly generated maze, with progressively more complex AI applied across three parts.

Built on [Gymnasium](https://gymnasium.farama.org/), inspired by [MiniGrid](https://minigrid.farama.org/).

---

## Repository Structure

```
AI_Dungeon_Maze/
├── Part_A/          # Base maze environment
├── Part_B_RL/       # Planning & Reinforcement Learning algorithms
└── Part_C_ML/       # Machine Learning + RL with entities
```

---

## Part A — Maze Environment

**Folder:** [`Part_A/`](Part_A/)

A custom Gymnasium environment implementing a randomly generated dungeon maze. Provides the base MDP used in Parts B and C.

| Component | Description |
|---|---|
| `core/` | Grid and object definitions |
| `envs/` | `DungeonMazeEnv` Gymnasium environment |
| `images/` | Sprite assets for entities |
| `manual_control.py` | Run the maze manually with keyboard |
| `tests.py` | Environment usage examples |

**MDP:**
- **Actions:** `turn_left`, `turn_right`, `move_forwards`
- **Observation:** robot (x,y), direction, 20×20 greyscale camera, target (x,y)
- **Reward:** −1 per step; −100 for crashing into a wall
- **Episode end:** reaching the target or crashing

---

## Part B — Planning & Reinforcement Learning

**Folder:** [`Part_B_RL/`](Part_B_RL/)

Classical planning and model-free RL algorithms applied to the maze. Each file is self-contained and can be run independently.

| File | Algorithm |
|---|---|
| `baseline_policies.py` | Random policy and all-forward policy rollouts |
| `policy_iteration.py` | Policy Iteration (policy evaluation + improvement) |
| `value_iteration.py` | Value Iteration (Bellman backup updates) |
| `monte_carlo.py` | Monte Carlo Control (epsilon-greedy, full episode returns) |
| `temporal_difference.py` | Q-Learning / TD with convergence tracking and heatmap visualisation |

**Setup:**
```bash
cd Part_B_RL
pip install -r requirements.txt
python policy_iteration.py
python temporal_difference.py
```

---

## Part C — Machine Learning & RL with Entities

**Folder:** [`Part_C_ML/`](Part_C_ML/)

Extends the maze with in-world entities (Orc, Wingedbat, Lizard, Human, Halfling). Applies supervised classification, unsupervised clustering, and TD learning in a populated maze.

| File | Method | Description |
|---|---|---|
| `Task1_Classification.py` | KNN + PCA | Classifies entity sprites; reports accuracy, precision, recall, F1 |
| `Task2_Clustering.py` | GMM + PCA | Unsupervised entity grouping via Gaussian Mixture Models |
| `Task3_TD.py` | Q-Learning (TD) | TD Q-learning in entity-populated maze with wall detection |

**Setup:**
```bash
cd Part_C_ML
pip install -r requirements.txt
python Task1_Classification.py
python Task2_Clustering.py
python Task3_TD.py
```

---

## Requirements

Each part has its own `requirements.txt`. Requires **Python 3.10+**.

| Part | Key dependencies |
|---|---|
| Part A | `gymnasium`, `numpy`, `pillow`, `pygame` |
| Part B | + `matplotlib`, `seaborn`, `tqdm` |
| Part C | + `scikit-learn`, `opencv-python`, `pandas` |

---

## License

MIT — see [LICENSE](LICENSE).
