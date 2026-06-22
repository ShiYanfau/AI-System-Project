# AI System Project

A collection of artificial intelligence projects covering probabilistic reasoning, search, reinforcement learning, decision trees, and Transformer-based classification. The repository contains assignments from the SS24 and SS25 AI System Project courses.

Each directory is an independent project with its own code, data, dependencies, running instructions, and solution summary.

## Projects

| Project | Assignment | Core approach |
|---|---|---|
| [Bayesian Network](Bayesian_network/) | SS25 2.1: Compute Blood Types | Bayesian-network inference over genotypes, phenotypes, and noisy blood-test observations |
| [Belief-State Search](Belief-stateSearch_BFS_greedy%20planning/) | SS24 2.0.A: Find the Wumpus Cave | Belief-state estimation, BFS-style cost propagation, and greedy action planning |
| [Hidden Markov Chain](Hidden_Markov_Chain/) | SS25 2.2: Catch the Wumpus | Hidden Markov Model filtering with GPS and microphone observations |
| [Truncated Policy Iteration](truncated_policy_iteration/) | SS25 2.3: Wumpus Quest | Markov Decision Process with truncated policy evaluation and greedy policy improvement |
| [Decision Tree and Information Gain](DecisionTree_and_InformationGain/) | SS25 2.4: Guess the Word | Bayesian candidate filtering and entropy-based information-gain search |
| [Transformer-Based Classifier](transformer_based_classifier/) | SS25 2.5: Classify Math Publications | MathML tokenization and a Transformer encoder for multiclass classification |

## Repository structure

```text
AI-System-Project/
|-- Bayesian_network/
|-- Belief-stateSearch_BFS_greedy planning/
|-- Hidden_Markov_Chain/
|-- truncated_policy_iteration/
|-- DecisionTree_and_InformationGain/
|-- transformer_based_classifier/
`-- README.md
```

## Getting started

Clone the repository:

```bash
git clone https://github.com/ShiYanfau/AI-System-Project.git
cd AI-System-Project
```

Choose a project, enter its directory, and follow its README. For example:

```bash
cd Hidden_Markov_Chain
python -m pip install numpy pandas
python example.py
```

The projects are not distributed as a shared Python package, so dependencies should be installed separately. A virtual environment is recommended:

```bash
python -m venv .venv
source .venv/bin/activate  # macOS or Linux
python -m pip install --upgrade pip
```

On Windows PowerShell, activate it with:

```powershell
.venv\Scripts\Activate.ps1
```

## Project overview

### Bayesian Network

Models family inheritance and blood-test evidence as a Bayesian network. The solution represents genotypes and phenotypes with conditional probability tables and supports direct, mixed, and potentially swapped pair tests.

Main entry point: `Bayesian_network/main.py`

[Documentation](Bayesian_network/README.md) · [Original solution summary](Bayesian_network/solution_summary.pdf)

### Belief-State Search

Plans a route to a hidden Wumpus cave when the agent does not know its exact starting position. It constructs a probability distribution over possible locations, propagates travel costs backward from cave cells, and greedily selects actions using expected remaining cost.

Main entry point: `Belief-stateSearch_BFS_greedy planning/client_simple.py`

[Documentation](Belief-stateSearch_BFS_greedy%20planning/README.md)

### Hidden Markov Chain

Tracks a moving Wumpus with noisy GPS and microphone readings. The implementation builds transition and observation matrices over location-action states, performs HMM filtering, and predicts a teleport location.

Main entry point: `Hidden_Markov_Chain/example.py`

[Documentation](Hidden_Markov_Chain/README.md) · [Original solution summary](Hidden_Markov_Chain/solution_summary.pdf)

### Truncated Policy Iteration

Models cave navigation, gold collection, bridge crossings, and Wumpus fights as an MDP. The agent allocates agility and fighting skills, builds the transition and reward models, and computes a policy through truncated policy iteration.

Main entry point: `truncated_policy_iteration/example.py`

[Documentation](truncated_policy_iteration/README.md) · [Original solution summary](truncated_policy_iteration/readme_and_solution_summary.pdf)

### Decision Tree and Information Gain

Solves simple and advanced word-guessing environments. The agent maintains a probability distribution over candidate words and chooses letter guesses that maximize expected information gain.

Main entry point: `DecisionTree_and_InformationGain/example2.py`

[Documentation](DecisionTree_and_InformationGain/README.md) · [Original solution summary](DecisionTree_and_InformationGain/solution_summary.pdf)

### Transformer-Based Classifier

Classifies mathematical publications from MathML formulas. The pipeline tokenizes formulas, builds a vocabulary, pads sequences, applies a Transformer encoder, and predicts publication categories with a supplied checkpoint.

Main inference entry point: `transformer_based_classifier/predict_example.py`

[Documentation](transformer_based_classifier/README.md) · [Original solution summary](transformer_based_classifier/solution_summary.pdf)

## Topics covered

- Bayesian networks and probabilistic inference
- Hidden Markov Models and sensor fusion
- Belief-state and shortest-path search
- Markov Decision Processes and policy iteration
- Entropy and information gain
- Transformer encoders and sequence classification

## Notes

- Some agents connect to the original course server and require a configuration file from their own project directory.
- Paths and default configurations may need to be adjusted before running locally.
- Several projects include submitted model checkpoints, datasets, feedback, and PDF solution summaries for reproducibility and reference.
