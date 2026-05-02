# SEMTM0016 – Dungeon Maze World: Part C (Classification, Clustering & RL with Entities)

## Overview

Machine learning and reinforcement learning applied to the Dungeon Maze World environment. Part C extends the base maze with in-world entities (Orc, Wingedbat, Lizard, Human, Halfling) and covers supervised classification, unsupervised clustering, and TD-learning in a populated maze.

Built on top of the [SEMTM0016_DungeonMazeWorld](https://gymnasium.farama.org/index.html) Gymnasium environment, inspired by [Minigrid](https://minigrid.farama.org/index.html).

## Setup

Requires Python 3.10 or above.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Files

| File | Method | Description |
|---|---|---|
| `Task1_Classification.py` | KNN + PCA | Classifies maze entity sprites using K-Nearest Neighbours with PCA dimensionality reduction; reports accuracy, precision, recall, F1, and confusion matrix |
| `Task2_Clustering.py` | GMM Clustering | Unsupervised grouping of entity images using Gaussian Mixture Models with PCA; evaluates cluster quality |
| `Task3_TD.py` | Q-Learning (TD) | TD-based Q-learning in a maze populated with entities; includes wall detection, maze population, convergence tracking, and policy visualisation |

Run any file directly from the project root:

```bash
python Task1_Classification.py
python Task2_Clustering.py
python Task3_TD.py
```

## Environment

The base `DungeonMazeEnv` (in `envs/`) provides:

- **Action Space:** `{turn_left, turn_right, move_forwards}`
- **Observation:** robot (x,y), cardinal direction, 20×20 greyscale camera view, target (x,y)
- **Rewards:** −1 per step; −100 for crashing into a wall
- **Episode end:** reaching the target or crashing
- **Entities:** Orc, Wingedbat, Lizard, Human, Halfling — sprite images in `images/`

Use `manual_control.py` to navigate the maze manually. See `tests.py` for environment usage examples.

## License

MIT — see [LICENSE](LICENSE).
