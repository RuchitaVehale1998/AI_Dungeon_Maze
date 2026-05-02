#Question 1

import numpy as np
import time
from envs.simple_dungeonworld_env import DungeonMazeEnv, Actions, Directions
import random

# Constants
#env = DungeonMazeEnv(render_mode="human", grid_size=SIZE)
# Constants
GRID_SIZE = 6
MAX_STEPS = 100

def rollout(env, policy, max_steps=MAX_STEPS):
    """Generate a trajectory using the given policy in the environment and calculate the total reward."""
    trajectory = []
    total_reward = 0  # Initialize total reward to 0
    observation, _ = env.reset(seed=2)  # Reset with a fixed seed
    
    for step in range(max_steps):
        state = tuple(observation["robot_position"])  # Get current position
        action = policy(state)  # Get action from policy
        prev_position = observation["robot_position"].copy()  # Store previous position

        # Take action and observe new state
        observation, reward, terminated, truncated, _ = env.step(action)

        trajectory.append((state, action, reward))

        # Add the reward to the total reward
        total_reward += reward

        # **Debugging Statements**
        print(f"Step {step + 1}:")
        print(f"  - Prev Position: {prev_position}")
        print(f"  - Action Taken: {action}")
        print(f"  - New Position: {observation['robot_position']}")
        print(f"  - Direction: {observation['robot_direction']}")
        print(f"  - Reward: {reward}")
        print(f"  - Total Reward so far: {total_reward}")
        print(f"  - Terminated: {terminated}\n")

        env.render()  # Render environment
        time.sleep(0.5)  # Slow down for visibility

        if terminated or truncated:
            break  # Stop if goal reached or episode ends
    
    print(f"Total reward at the end: {total_reward}")  # Final total reward
    return trajectory, total_reward  # Return both trajectory and total reward


def random_policy(state):
    """Returns a random action from the action space."""
    return random.choice([Actions.move_forwards, Actions.turn_right, Actions.turn_left])

def all_forward_policy(observation):
    """Returns the move forward action for all states."""
    return Actions.move_forwards

def custom_policy(observation):
    """Rule-based policy: turns left if a wall is ahead, otherwise moves forward."""
    observation = env.get_observations()
    
    # Check if the robot's camera sees a wall directly in front
    if "robot_camera_view" in observation and np.all(observation["robot_camera_view"] == 0):  
        return Actions.turn_left  # Turn left if a wall is detected
    
    return Actions.move_forwards  # Otherwise, move forward

# Initialize the environment
env = DungeonMazeEnv(grid_size=GRID_SIZE, render_mode="human")


#Run rollouts with different policies
print("Running Random Policy...")
trajectory_random = rollout(env, random_policy)
print("Random Policy Trajectory:", trajectory_random)


# print("\nRunning All-Forward Policy...")
# trajectory_forward = rollout(env, all_forward_policy)
# print("All-Forward Policy Trajectory:", trajectory_forward)


# print("\nRunning Custom Policy...")
# trajectory_custom = rollout(env, custom_policy)
# print("Custom Policy Trajectory:", trajectory_custom)
