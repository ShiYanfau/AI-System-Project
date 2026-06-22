# Belief-State Search for the Wumpus Cave

Repository for SS24 Assignment 2.0.A (Warm-up): **Find the Wumpus Cave**.

The submitted implementation is Agent 280. According to the original [grading feedback](feedback.md), it performed well in environment 5 and received 75 points for the agent.

## Requirements

- Python 3.10 or newer
- NumPy
- Requests

Install the Python dependencies with:

```bash
python -m pip install numpy requests
```

## Project structure

```text
Belief-stateSearch_BFS_greedy planning/
|-- agent-configs/
|   |-- env-1.json
|   |-- env-2.json
|   |-- env-3.json
|   |-- env-4.json
|   `-- env-5.json
|-- client_simple.py
|-- feedback.md
`-- README.md
```

The files in `agent-configs/` contain the server URL, environment name, agent identifier, and authentication data. Do not publish additional copies of these credentials.

## Running the agent

At the bottom of `client_simple.py`, change `json_path` to the environment that you want to run. The path is resolved from the current working directory:

```python
json_path = "agent-configs/env-5.json"
```

Then run the client from this directory:

```bash
cd 'Belief-stateSearch_BFS_greedy planning'
python client_simple.py
```

The client continuously requests tasks from the server, calls `agent_function` for every percept, and returns an action plan of the form:

```python
{
    "actions": ["GO south", "GO east", "GO north"],
    "expected-time": 7.5,
}
```

Set `single_request=True` in the final `run(...)` call when debugging one request at a time. Stop the continuous client with `Ctrl+C`.

## Solution summary

### Assignment description

The agent receives:

- a square terrain map;
- a noisy observation of its current cell type;
- a Boolean echo observation;
- a maximum time budget.

Its location is hidden. The goal is to return a sequence of movements that reaches a Wumpus cave quickly despite uncertainty about the starting position.

The implementation solves the problem in four stages:

```mermaid
flowchart TD
    A["Parse and expand the terrain map"] --> B["Build a belief over possible start cells"]
    B --> C["Propagate minimum travel costs backward from every cave"]
    C --> D["Choose actions using expected remaining cost"]
    D --> E["Return the action sequence and expected time"]
```

### Terrain representation

The map is converted to both a character array and a numeric cost array. A one-cell border of `M` cells is added around the original map to make boundary handling easier.

| Symbol | Meaning in the implementation | Traversal cost |
|---|---|---:|
| `W` | Wumpus cave / target | 0 |
| `M` | Regular map cell and padded boundary | 1 |
| `B` | Observable terrain type | 1 |
| `C` | Observable terrain type | 1 |
| `P` | Expensive terrain | 4 |

The code records the coordinates of every terrain type so that it can construct possible starting states and locate all targets.

### Belief over the starting position

The agent represents uncertainty with a probability map over possible starting cells.

- If the observed cell is `P` or `M`, probability is distributed uniformly over all matching cells.
- Observations `B` and `C` are noisy. The implementation assumes an 80% probability of reporting the true type and a 20% probability of confusing `B` with `C`.
- The prior probability of each type is estimated from the number of `B` and `C` cells in the map.

For a true cell type $S$ and observation $O$, this is a direct application of Bayes' rule:

$$
P(S \mid O)
=
\frac{P(O \mid S)P(S)}{P(O)}
$$

The posterior mass for a type is divided uniformly among all cells of that type.

### Echo update

When `P` cells exist, the echo observation reweights the initial belief according to the squared distance to the nearest `P` cell. For distance $d$:

$$
w(s) =
\begin{cases}
1, & d=0 \\
1/d^2, & d>0
\end{cases}
$$

If the echo is false, the implementation uses the complementary weight $1-w(s)$. These weights are multiplied into the start-position probability map before planning.

### Minimum-time map

The agent initializes every entry of `time_map` to a large value and sets each cave cell to zero. Starting from every cave, `bf_search` repeatedly relaxes neighboring cells:

$$
T(v) \leftarrow
\min\left(T(v),\;T(u)+c(v)\right)
$$

where $c(v)$ is the traversal cost of the neighboring cell. The resulting map estimates the minimum remaining travel time from every position to the nearest cave.

Although the original directory name mentioned A*, the submitted code uses a FIFO queue with repeated cost relaxation. It is therefore best described as BFS-style cost propagation rather than a conventional A* search.

### Greedy belief-state planning

The planner simultaneously simulates every possible starting position. For each candidate movement $a$, it scores the destination cells using the belief-weighted minimum-time map:

$$
J(a)
=
\sum_s P(s \mid O)\,T(s+a)
$$

The action with the smallest score is appended to the plan. Small penalties discourage immediately reversing the previous movement and slightly penalize sideways alternatives. If several actions have the same score, one is selected randomly.

After every simulated movement, a possible start state is removed from the active belief when it reaches a cave or exhausts the time budget. Planning stops when all possible states are resolved or the generated sequence reaches the budget.

The returned `expected-time` is the belief-weighted travel time of the simulated states, clipped by `max-time`.

## Limitations and possible improvements

- The weighted terrain costs are handled with a FIFO queue. Dijkstra's algorithm would provide a clearer shortest-path guarantee, while A* could reduce the explored area when planning toward a known target.
- The planner generates an open-loop action sequence from the initial observation. Updating the belief after new observations would make it more robust.
- Greedy one-step action selection can miss a better long-term information-gathering route. A belief-state search could compare complete contingent plans.
- Coordinate handling alternates between `(x, y)` and NumPy `(row, column)` conventions. A single coordinate representation would make the implementation easier to maintain.
- Random tie-breaking makes repeated runs nondeterministic. A fixed seed or deterministic priority order would make results reproducible.
