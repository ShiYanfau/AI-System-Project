# Hidden Markov Chain

Repository for SS25 Assignment 2.2, Team 263: **Catch the Wumpus**.

> The original solution summary is also available as [solution_summary.pdf](solution_summary.pdf).

## Requirements

- Python 3.10 or newer
- NumPy
- pandas

## Project structure

```text
Hidden_Markov_Chain/
|-- agent-configs/
|-- transition_matrix.py
|-- observation_matrix.py
|-- data_loader.py
|-- example.py
|-- only_gps.py
|-- tools.py
|-- client.py
`-- solution_summary.pdf
```

## Running the agent

The active environment is selected in `example.py`:

```python
config_file = "./agent-configs/ss25-2.2.5.json"
```

Run the client from this directory:

```bash
python example.py
```

The original reported result was **0.582** using GPS and microphones with Agent 355. Results can be viewed on the [SS25 2.2.5 environment page](https://aisysproj.kwarc.info/env/ss25-2.2.5).

## Solution summary

### Observation model

The Wumpus is tracked through two sensor types.

**GPS tracker.** The GPS reports one grid coordinate. It reports:

- the true square with probability 20%;
- each of the eight immediately adjacent squares with probability 6%;
- each of the sixteen squares in the next outer ring with probability 2%.

The cave is only $7 \times 5$, but the noisy GPS can report coordinates outside the map.

**Microphones.** Five microphones are fixed at known cave coordinates and each produces one of three readings: 0 (silent), 1 (quiet), or 2 (loud). If the Wumpus ends its move on a microphone's square, the reading is always loud. Otherwise, the signal is $N/d^2$, where $d$ is the Euclidean distance to the Wumpus and:

- $N \sim U[1,10]$ if the Wumpus moved;
- $N \sim U[0.5,2]$ if it stayed in place.

The microphone classifies the signal as follows:

| Signal | Silent | Quiet | Loud |
|---|---:|---:|---:|
| $N/d^2 < 0.25$ | 0.8 | 0.1 | 0.1 |
| $0.25 \leq N/d^2 < 1$ | 0.0 | 0.9 | 0.1 |
| $N/d^2 \geq 1$ | 0.0 | 0.0 | 1.0 |

### Filtering and prediction

The solution constructs a Hidden Markov Model and uses filtering plus one-step prediction. With $T$ as the transition matrix, $O_a$ as the diagonal observation matrix for observation $a$, and $\alpha$ as a normalization constant:

$$
\mathbf{f}_{1:a} = \alpha\left(\mathbf{f}_{1:a-1} T O_a\right)
$$

$$
\mathbf{f}_{1:a+1} = \alpha\left(\mathbf{f}_{1:a} T\right)
$$

### State space

There are 35 grid positions and five possible previous actions. A state is represented as:

```text
(current_location, previous_action)
```

For example, `((3, 3), (1, 0))` means that the Wumpus is currently at `(3, 3)` and arrived using action `(1, 0)`.

This produces $35 \times 5 = 175$ states. The initial distribution is uniform:

```python
self.state_min1 = np.full((1, 175), 1.0 / 175)
```

### Transition matrix

The transition matrix has shape $175 \times 175$. Both its rows and columns are labeled by states; rows represent the current state and columns represent the next state.

```python
label = []
for i in range(7):
    for j in range(5):
        label.append(((i, j), (0, 0)))
        label.append(((i, j), (1, 0)))
        label.append(((i, j), (-1, 0)))
        label.append(((i, j), (0, 1)))
        label.append(((i, j), (0, -1)))

n = len(label)  # 175
df = pd.DataFrame(
    np.zeros((n, n), dtype=float),
    index=label,
    columns=label,
)
```

Transition probabilities are recalculated for every state.

### GPS observation matrix

The initial GPS observation table has shape $35 \times 99$:

- 35 rows for the true grid locations;
- 99 columns for reported locations from `(-2, -2)` through `(8, 6)`.

```python
label_x = []
for i in range(7):
    for j in range(5):
        label_x.append((i, j))

label_y = []
for i in range(-2, 9):
    for j in range(-2, 7):
        label_y.append((i, j))

df = pd.DataFrame(
    np.zeros((len(label_x), len(label_y)), dtype=float),
    index=label_x,
    columns=label_y,
)
```

Every row is normalized to sum to 1. The table is then expanded by repeating each location row five times, producing a $175 \times 99$ matrix aligned with the full state space.

### Microphone observation matrix

With five microphones and three possible readings per microphone, the matrix has $3^5 = 243$ observation columns and 175 state rows.

A first approach would multiply independent marginal microphone probabilities:

$$
P(0,1,2,2,1) = P(M_1=0)P(M_2=1)P(M_3=2)P(M_4=2)P(M_5=1)
$$

This is incorrect after marginalizing each microphone independently because all five readings share the same latent noise intensity $N$. They are conditionally independent only after conditioning on $N$. The correct joint likelihood is therefore:

$$
P(\mathbf{o}\mid x)
= \int_a^b
\left[\prod_m P_m(o_m\mid N,x)\right]
\frac{dN}{b-a}
$$

where $[a,b]$ is `[0.5, 2]` when the Wumpus stayed and `[1, 10]` when it moved.

```mermaid
flowchart TD
    N["Shared latent noise N"] --> M1["Microphone 1 reading"]
    N --> M2["Microphone 2 reading"]
    N --> M3["Microphone 3 reading"]
    N --> M4["Microphone 4 reading"]
    N --> M5["Microphone 5 reading"]
```

The implementation integrates this piecewise-constant likelihood by splitting the noise interval at every microphone threshold:

```python
for state in label_x:  # 175 rows
    position, prev_action = state
    d2_list = get_distance(position, mic_position)

    if prev_action == (0, 0):
        n_min, n_max = 0.5, 2.0
    else:
        n_min, n_max = 1.0, 10.0

    cuts = {n_min, n_max}
    threshold_list = []
    for d2 in d2_list:
        t1 = np.clip(d2 * 0.25, n_min, n_max)
        t2 = np.clip(d2, n_min, n_max)
        cuts.update([t1, t2])
        threshold_list.append((t1, t2))

    cuts = sorted(cuts)

    for observation in label_y:  # (s1, ..., s5)
        likelihood = 0.0
        for k in range(1, len(cuts)):
            left, right = cuts[k - 1], cuts[k]
            segment_length = right - left
            if segment_length == 0:
                continue

            segment_probability = 1.0
            for m in range(5):
                t1, t2 = threshold_list[m]
                observed_level = observation[m]

                if left < t1:
                    region = 0
                elif left < t2:
                    region = 1
                else:
                    region = 2

                segment_probability *= tables[observed_level][region]
                if segment_probability == 0.0:
                    break

            likelihood += segment_probability * segment_length

        df_mic.at[state, observation] = likelihood / (n_max - n_min)
```

### Inference and action selection

After applying the GPS and microphone observations, the filtered distribution over 175 states is collapsed into probabilities over the 35 grid positions. The agent selects a teleport location when its maximum probability exceeds a decreasing threshold, or when no attempts remain:

```python
self.threshold = 0.55
self.threshold -= (5 - attempt_time) * 0.01

if max_value > self.threshold or attempt_time == 0:
    self.return_str = f"PORTAL {position[0]},{position[1]}"
```
