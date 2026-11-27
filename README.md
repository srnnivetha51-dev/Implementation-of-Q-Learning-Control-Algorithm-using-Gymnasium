# Implementation-of-Q-Learning-Control-Algorithm-using-Gymnasium

## Aim

To implement the **Q-Learning control algorithm** using the Gymnasium `FrozenLake-v1` environment and learn an optimal action-value function that enables the agent to select suitable actions for reaching the goal state while avoiding holes.

---

## Problem Statement

Implement the Q-Learning algorithm to train an agent in the CliffWalking environment. The agent must learn the optimal path from the starting state to the goal state while avoiding the cliff, which gives a large negative reward.

## Software Requirements

- **Programming Language:** Python
- **Platform:** Jupyter Notebook / Google Colab
- **Libraries:**
  - NumPy
  - Matplotlib
  - Gymnasium

---

## Environment Description

The CliffWalking environment consists of a **4 × 12 grid**.

- **Total States:** 48
- **Total Actions:** 4
- **Starting Position:** Bottom-left corner
- **Goal Position:** Bottom-right corner
- **Cliff:** Cells between the starting position and goal position in the bottom row.

### Rewards

The agent receives the following rewards:

| Action | Reward |
|---|---:|
| Normal movement | -1 |
| Falling into the cliff | -100 |
| Reaching the goal | 0 |

The agent must learn a safe and optimal path to reach the goal while avoiding the cliff.



## Theory

Q-Learning estimates the optimal action-value function directly.

The action-value function $Q(s,a)$ represents the expected return obtained when the agent takes action $a$ in state $s$, and then follows the best possible policy afterward.

The Q-Learning update rule is:

$$
Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha
\left[
R_{t+1} + \gamma \max_{a} Q(S_{t+1},a) - Q(S_t,A_t)
\right]
$$

Where:

| Symbol | Meaning |
|---|---|
| $S_t$ | Current state |
| $A_t$ | Current action |
| $R_{t+1}$ | Reward received after taking action $A_t$ |
| $S_{t+1}$ | Next state |
| $\alpha$ | Learning rate |
| $\gamma$ | Discount factor |
| $Q(s,a)$ | Action-value function |
| $max_{a} Q(S_{t+1},a)$ | Maximum action value in the next state |

---

## Epsilon-Greedy Action Selection

During training, the agent uses epsilon-greedy action selection.

With probability $\epsilon$, the agent explores by selecting a random action.

With probability $1-\epsilon$, the agent exploits by selecting the action with the highest Q-value.

$$
a =
\begin{cases}
\text{random action}, & \text{with probability } \epsilon \\
\arg\max_{a} Q(s,a), & \text{with probability } 1-\epsilon
\end{cases}
$$

---
## Algorithm

1. Import the required Python libraries.
2. Create the `CliffWalking-v1` environment using Gymnasium.
3. Initialize the Q-table with zeros.
4. Set the hyperparameters such as learning rate, discount factor, epsilon, epsilon decay and minimum epsilon.
5. Reset the environment and obtain the initial state.
6. Select an action using the epsilon-greedy strategy.
7. Execute the selected action and observe the next state, reward and termination status.
8. Update the Q-table using the Q-Learning update rule.
9. Update the current state and calculate the total episode reward.
10. Repeat the process until the episode terminates or reaches the maximum number of steps.
11. Reduce epsilon after each episode to decrease exploration gradually.
12. Repeat the training process for 10,000 episodes.
13. Calculate the state-value function using the maximum Q-value of each state.
14. Generate the learned policy by selecting the action with the highest Q-value for each state.
15. Display the final Q-table, estimated state-value function, learned policy and average reward over the last 1,000 episodes.


## Python Program

```
# -------------------------------------------------
# Q-Learning Training
# -------------------------------------------------

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------
# Create CliffWalking Environment
# -------------------------------------------------
env = gym.make("CliffWalking-v1")

n_states = env.observation_space.n
n_actions = env.action_space.n

# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------

alpha = 0.1
gamma = 0.99
epsilon = 1.0
epsilon_decay = 0.9995
epsilon_min = 0.01
episodes = 10000
max_steps = 200

# -------------------------------------------------
# Initialize Q-table
# -------------------------------------------------

Q = np.zeros((n_states, n_actions))
# -------------------------------------------------
# Epsilon-Greedy Action Selection
# -------------------------------------------------

def choose_action(state):
    if np.random.random() < epsilon:
        return env.action_space.sample()
    else:
        return np.argmax(Q[state])

# -------------------------------------------------
# Q-Learning Training
# -------------------------------------------------

episode_rewards = []

for episode in range(episodes):

    state, info = env.reset()
    total_reward = 0

    for step in range(max_steps):

        action = choose_action(state)

        next_state, reward, terminated, truncated, info = env.step(action)

        # Q-Learning Update
        Q[state, action] += alpha * (
            reward + gamma * np.max(Q[next_state]) - Q[state, action]
        )

        state = next_state
        total_reward += reward

        if terminated or truncated:
            break

    episode_rewards.append(total_reward)

    # Epsilon Decay
    epsilon = max(epsilon_min, epsilon * epsilon_decay)
    
# -------------------------------------------------
# Calculate State Values and Learned Policy
# -------------------------------------------------

state_values = np.max(Q, axis=1)
learned_policy = np.argmax(Q, axis=1)
# -------------------------------------------------
# Display Functions
# -------------------------------------------------

def print_value_function(values):

    print("\nEstimated State-Value Function:")
    print(np.round(values.reshape(4, 12), 2))


def print_policy(policy):

    action_symbols = {
        0: "U",
        1: "R",
        2: "D",
        3: "L"
    }

    policy_grid = np.array(
        [action_symbols[action] for action in policy]
    ).reshape(4, 12)

    print("\nLearned Policy:")
    print(policy_grid)


# -------------------------------------------------
# Output
# -------------------------------------------------
print("NAME: S R NIVEDHITHA")
print("REG NO: 212225240102")
print("\nFinal Q-table:")
print(np.round(Q, 2))

print_value_function(state_values)
print_policy(learned_policy)

average_reward = np.mean(episode_rewards[-1000:])

print("\nAverage reward over last 1000 episodes:", average_reward)

# -------------------------------------------------
# Plot Learning Curve
# -------------------------------------------------

window = 500

moving_average = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode="valid"
)

plt.figure(figsize=(8, 5))
plt.plot(moving_average)
plt.xlabel("Episode")
plt.ylabel("Average Reward")
plt.title("Q-Learning Curve - CliffWalking")
plt.grid(True)
plt.show()

env.close()

```
---

## Output

```
Final Q-table:

<img width="142" height="338" alt="Screenshot 2026-11-27 083618" src="https://github.com/user-attachments/assets/88816d38-4cf6-46e6-92a9-bff44e3d775e" />




Estimated State-Value Function:


<img width="242" height="73" alt="Screenshot 2026-11-27 083531" src="https://github.com/user-attachments/assets/23748f9d-843a-4b9f-9bc5-1b48b4982ff1" />




Learned Policy:

<img width="176" height="48" alt="Screenshot 2026-11-27 083536" src="https://github.com/user-attachments/assets/6a2feb9d-2bf3-4d85-8ee6-4e406afb2bfe" />



Average reward over last 1000 episodes: 


## Result
<img width="389" height="235" alt="Screenshot 2026-11-27 083306" src="https://github.com/user-attachments/assets/51b55428-cc66-463a-8658-1b29cf396478" />

```
The Q-Learning control algorithm was successfully implemented using the Gymnasium CliffWalking-v1 environment. The agent learned action values through repeated interactions and developed a policy to reach the goal while avoiding the cliff.



```

---

## Inference

- Q-Learning learns the action-value function through repeated interaction with the environment.
- The epsilon-greedy strategy balances exploration and exploitation.
- The agent learns to avoid the cliff due to the large negative reward.
- The learned policy helps the agent identify a safe path to reach the goal.
- Epsilon decay gradually reduces random actions and encourages exploitation.
- Repeated training improves the agent's ability to select suitable actions.
- The final Q-table represents the learned action values for all states and actions.t





---

