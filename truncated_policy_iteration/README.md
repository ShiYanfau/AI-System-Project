# Truncated Policy Iteration

Repository for SS25 Assignment 2.3, Team 375: **Wumpus Quest**.

The submitted implementation is Agent 201.

> The original solution summary is also available as [readme_and_solution_summary.pdf](readme_and_solution_summary.pdf).

## Requirements

- Python 3.10 or newer
- Matplotlib
- NumPy
- pandas

## Project structure

```text
truncated_policy_iteration/
|-- agent-configs/
|-- TruncatedPolicyIteration.py
|-- data_loader.py
|-- example.py
|-- tools.py
|-- client.py
`-- readme_and_solution_summary.pdf
```

## Running the agent

The original summary includes several setup notes:

1. Remove or comment out the obsolete lowercase import in `example.py`:

   ```python
   # from truncated_policy_iteration import TruncatedPolicyIteration
   ```

   The active implementation is imported from `TruncatedPolicyIteration.py`.

2. `tools.py` currently selects the macOS Matplotlib backend:

   ```python
   matplotlib.use("MacOSX")
   ```

   On Linux or Windows, use a backend available on the target system, for example:

   ```python
   matplotlib.use("Agg")  # or "TkAgg"
   ```

3. The default discount factor in `TruncatedPolicyIteration.py` is `0.99`. It can be changed to `0.995` for greater long-term accuracy, but convergence becomes slower because the state space is large.

4. Keep `parallel_runs=False`. The submitted implementation is not reliable with bundled parallel requests. If interrupted server-side processes need to be cleared, set `kill_process=True` so the agent returns a legal random action.

Select the desired configuration in `example.py`, then run:

```bash
python example.py
```

## Solution summary

### Assignment description

The task is to guide an agent through a dangerous cave, collect as much gold as possible, and return safely to the exit. Before entering the cave, the agent allocates limited skill points between agility and fighting.

The environment is stochastic:

- movement can deviate from the intended direction;
- bridge crossings and Wumpus fights have probabilistic outcomes;
- falling into a pit or losing a fight causes death and loss of all carried gold.

The problem is modeled as a Markov Decision Process (MDP). The objective is to find a policy that balances risk and reward to maximize the expected gold successfully carried out of the cave.

### Truncated policy iteration

The core algorithm alternates between truncated policy evaluation and greedy policy improvement. The implementation uses `n_truncated = 500`.

For policy evaluation:

$$
v_k^{(j+1)}(s)
= \sum_a \pi_k(a\mid s)
\sum_{s'} p(s'\mid s,a)
\left[R(s') + \gamma v_k^{(j)}(s')\right]
$$

For policy improvement:

$$
Q_k^{(j)}(s,a)
= \sum_{s'} p(s'\mid s,a)
\left[R(s') + \gamma v_k^{(j)}(s')\right]
$$

$$
\pi_{k+1}(a\mid s)
=
\begin{cases}
1, & a \in \arg\max_{a'} Q_k^{(j)}(s,a') \\
0, & \text{otherwise}
\end{cases}
$$

### State space

There are normal states and terminal states.

A normal state has the form:

```text
(location, gold_mask, wumpus_mask)
```

The bit masks record whether each gold item remains and whether each Wumpus is alive. For example:

```text
((5, 4), "101", "10")
```

This means the agent is at `(5, 4)`, the second of three gold items has been collected, and the second of two Wumpuses has been defeated.

Terminal states are:

- exit states at location `(100, 100)`, with the corresponding gold and Wumpus masks;
- a dead state at location `(-1, -1)`.

The total state-space size is:

$$
(\text{reachable positions} + \text{exit position} + \text{death position})
\times 2^{\#\text{gold}}
\times 2^{\#\text{wumpus}}
$$

### Action space

The full action set is:

```text
{EXIT, FIGHT, NORTH, SOUTH, EAST, WEST}
```

Available actions depend on the current location:

| Location type | Available actions |
|---|---|
| Normal | `NORTH`, `SOUTH`, `EAST`, `WEST` |
| Wumpus | `FIGHT`, `NORTH`, `SOUTH`, `EAST`, `WEST` |
| Start | `EXIT`, `NORTH`, `SOUTH`, `EAST`, `WEST` |

An action-check method prevents unavailable actions from being selected.

### Reward model

The expected transition reward is:

$$
R(s,a,s') = P(s'\mid s,a)r(s')
$$

Rewards are received only on entering an exit state or the dead state. The direct-exit reward is reduced to encourage exploration.

| Destination state | Reward |
|---|---:|
| `((100,100), "11", "11")` | 0.8 |
| `((100,100), "01", "11")` | 2.0 |
| `((100,100), "10", "11")` | 2.0 |
| `((100,100), "00", "11")` | 3.0 |
| `((100,100), "00", "10")` | 3.0 |
| `((100,100), "01", "00")` | 2.0 |
| Other intermediate entries | -0.005 |
| `((-1,-1), "11", "11")` | -0.8 |

### Transition model

#### Skill allocation

The submitted strategy counts bridges and Wumpuses and allocates the available skill points in proportion to those counts. For example, with two bridges and one Wumpus, the allocation is:

```python
{"agility": 8, "fighting": 4}
```

This determines bridge-crossing and fighting success probabilities, as well as their corresponding death probabilities.

#### Transition matrix

Terminal states appear only as columns, not as source-state indices. The matrix includes the probabilities of:

- winning or dying in combat;
- successfully crossing or dying on a bridge;
- deviating from the intended movement direction;
- reaching an exit or dead state.

An illustrative fragment is:

| `(state, action)` | `s'1` | `s'2` | `(bridge, gold_mask, wumpus_mask)` | ... | `exit_state` | `dead_state` |
|---|---:|---:|---:|---:|---:|---:|
| `(state1, a1)` | 0.1 | 0.0 | 0.0 | ... | 0.9 | 0.0 |
| `(state1, a2)` | 0.0 | 0.0 | 0.9 | ... | 0.0 | 0.0 |
| `(state2, a3)` | ... | ... | ... | ... | ... | ... |
| `(state2, a5)` | ... | ... | 0.87 | ... | ... | 0.13 |

### Initial policy

Every legal action has equal probability in the initial policy:

| State | NORTH | SOUTH | EAST | WEST | EXIT | FIGHT |
|---|---:|---:|---:|---:|---:|---:|
| `s1` | 0.33 | 0.33 | 0.33 | 0.00 | 0.00 | 0.00 |
| `s2` | 0.25 | 0.25 | 0.25 | 0.25 | 0.00 | 0.00 |

### Discount factor

The proposed discount factor is $\gamma = 0.995$ so that the agent values long-term outcomes. A value of `0.99` trades some accuracy for faster convergence.

## Improvements and outlook

The main limitation is computation time. The state space is very large, DataFrame lookups are expensive, and a discount factor close to 1 slows convergence. Truncation helps, but does not remove the bottleneck.

Two possible improvements are:

1. Approximate the policy or Q-function with a learned function, such as a neural network, instead of storing and repeatedly updating every state.
2. Allocate skill points based on the most promising paths rather than only the total number of bridges and Wumpuses. One approach is to generate candidate paths between the start and each gold item, score their bridge and Wumpus risks, select a useful path combination with tree search or minimax, and allocate skills according to the selected risks. This is still approximate and may reach a local optimum, but should improve over count-only allocation.
