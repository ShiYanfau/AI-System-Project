# Decision Tree and Information Gain

Repository for SS25 Assignment 2.4, Team 006: **Guess the Word**.

The implementation supports both the simple and advanced environments with Agent 647.

> The original solution summary is also available as [solution_summary.pdf](solution_summary.pdf).

## Requirements

- Python 3.10 or newer
- NumPy

## Project structure

```text
DecisionTree_and_InformationGain/
|-- GuessWordAgent_advanced_and_simple.py
|-- data_loader.py
|-- example2.py
|-- client.py
|-- simple-env.json
|-- advanced-env.json
|-- wordlist.txt
`-- solution_summary.pdf
```

## Running the agent

Choose the environment in `example2.py` by setting `path` to the corresponding configuration file:

```python
path = "simple-env.json"
# path = "advanced-env.json"
```

The agent detects the rule variant from the final character of the environment name (`simple` ends in `e`, while `advanced` ends in `d`). Then run:

```bash
python example2.py
```

## Solution summary

### Assignment description

The task is to build an intelligent agent for a word-guessing game similar to Hangman. The agent receives the current feedback and the history of previous guesses, then responds with either a letter or a complete word. The objective is to minimize the average number of guesses needed to identify the hidden word.

There are two rule variants:

- **Simple rules:** each dash represents one hidden letter. Guessing a letter reveals all occurrences of that letter.
- **Advanced rules:** only one randomly selected occurrence of a guessed letter is revealed, and extra dashes disguise the true word length. Probability updates therefore need to account for both hidden positions and uncertain length.

Words are drawn from a curated noun list using a special prior:

- 50% probability that the word contains the letter `X`.
- 50% probability that the word does not contain `X`.

This sampling rule is included in each candidate word's prior probability.

### Information gain

The agent chooses informative letter guesses by comparing the entropy before and after a possible response:

$$
IG = H(\text{prior}) - \mathbb{E}[H(\text{posterior})]
$$

For a candidate letter $L$ with response set $R$:

$$
IG(L) = H(\text{prior}) - \sum_{r \in R} P(r) H(\text{posterior}(r))
$$

where entropy is:

$$
H(P) = -\sum_i p_i \log_2 p_i
$$

### Key data structures

- `self.letters`: the 26 candidate letters.
- `self.word_dict`: candidate words and their probabilities, including the special prior.
- `self.mask_table`: a precomputed mapping of the form `word -> letter -> mask_list`, used to accelerate filtering and response bucketing.
- `self.letter_not_in`: letters known not to occur in the target word.
- `self.fixed_letter`: revealed letters whose positions are fixed. This is used only under the advanced rules.

For example:

```python
self.mask_table["apple"] = {
    "a": [1],       # 2^0
    "b": [],
    "c": [],
    "d": [],
    "e": [16],      # 2^4
    # ...
    "l": [8],       # 2^3
    # ...
    "p": [2, 4],    # 2^1, 2^2
    # ...
}
```

### Agent pipeline

```mermaid
flowchart TD
    A["Receive current feedback and guess history"] --> B["Process previous guesses"]
    B --> C["Check whether feedback changed"]
    C --> D["Determine or update the possible word length"]
    D --> E["Build the current letter mask"]
    E --> F["Filter and renormalize word probabilities"]
    F --> G["Find the highest-probability word"]
    G --> H{"Probability reaches threshold?"}
    H -- Yes --> I["Guess the complete word"]
    H -- No --> J["Choose the letter with maximum information gain"]
    I --> K["Send guess to the server"]
    J --> K
    K --> A
```

The processing details are:

1. If previous guesses exist, inspect the most recent guess.
2. If it was a complete word, remove it from `word_dict` and `mask_table`, then renormalize the remaining probabilities.
3. If it was a letter and the feedback did not change:
   - Under advanced rules, move a newly observed letter to `fixed_letter`; otherwise add it to `letter_not_in`.
   - Under simple rules, add the letter to `letter_not_in`.
4. Filter candidates by the observed length when the length becomes known. This is done once and only in the simple environment.
5. Construct the current letter mask from the feedback and `letter_not_in`.
6. Remove candidates that do not match the mask. Under advanced rules, account for limited weighting and apply `fixed_letter` as an additional filter.
7. If the most probable word exceeds the decision threshold, guess the word directly.
8. Otherwise, bucket every possible response and select the letter with the greatest expected information gain. In the advanced environment, responses are distinguished by positional-mask lists rather than only by the sum of masks.
