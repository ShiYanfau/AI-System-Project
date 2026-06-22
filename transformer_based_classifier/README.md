# Transformer-Based Math Publication Classifier

Repository for SS25 Assignment 2.5, Team 434: **Classify Math Publications**.

> The original solution summary is also available as [solution_summary.pdf](solution_summary.pdf).

## Requirements

- Python 3.10 or newer
- PyTorch
- NumPy
- pandas
- Matplotlib

## Project structure

```text
transformer_based_classifier/
|-- dataloader.py
|-- train_utils.py
|-- test.py
|-- main.py
|-- predict_example.py
|-- evaluate.py
|-- model_epoch50.ckpt
|-- transformer/
|   |-- TransformerClassifier.py
|   |-- Encoder.py
|   |-- MultiHeadAttention.py
|   `-- ...
`-- solution_summary.pdf
```

## Running inference

Use the supplied checkpoint, the original training data (to rebuild the same vocabulary and label mapping), and the test data:

```bash
python predict_example.py \
  --ckpt model_epoch50.ckpt \
  --train training-data.jsonl \
  --test example-test-data.jsonl \
  --out my-results.json
```

The predictions are written to `my-results.json`. If the reference labels are available, evaluate them with:

```bash
python evaluate.py example-test-results.json my-results.json
```

## Solution summary

### Assignment description

The objective is to classify mathematical publications by converting their formulas into token sequences and training a Transformer encoder as a multiclass classifier.

### Formula tokenization and data loading

The data-loading module converts raw JSONL samples into batches of tensors for model training:

```mermaid
flowchart TD
    A["Load raw JSONL data"] --> B["Extract formulas and tokenize MathML"]
    B --> C["Build token vocabulary and label mapping"]
    C --> D["Convert tokens and labels to numeric IDs"]
    D --> E["Pad or truncate sequences"]
    E --> F["Create attention masks"]
    F --> G["Build PyTorch Dataset and DataLoader"]
```

The formulas are stored as MathML. The lightweight tokenization strategy parses the XML structure and extracts element tags and text content. It normalizes token categories so that:

- variables become `<ID>`;
- numbers become `<NUM>`;
- operators such as `+`, `=`, and `<=` are retained.

During preprocessing, the module counts tokens, builds the vocabulary, and inserts special symbols such as `<PAD>` and `<UNK>`. It also discovers the category labels and maps them to numeric IDs.

Every sample is converted into a numeric sequence and then truncated or padded to a common length. An attention mask marks padding positions so that the Transformer ignores them.

The loader returns:

1. the training `DataLoader`;
2. the vocabulary size;
3. the number of classes;
4. vocabulary and label mapping metadata for consistent inference.

### Transformer classifier

Only the encoder side of the Transformer is needed for classification. The model uses four encoder layers, each with four attention heads. The encoder output is pooled and passed through a fully connected layer to produce class logits.

```mermaid
flowchart BT
    A["Input token IDs"] --> B["Token embeddings"]
    B --> C["Add positional encoding"]
    C --> D["4 x Transformer encoder blocks"]
    D --> E["Pooling"]
    E --> F["Fully connected layer"]
    F --> G["Predicted class"]
```

Each encoder block follows the architecture from *Attention Is All You Need*: multi-head self-attention, residual connections with normalization, and a position-wise feed-forward network.

### Training

```mermaid
flowchart TD
    A["Load the dataset"] --> B["Initialize the model"]
    B --> C["Set up the Adam optimizer"]
    C --> D["Train for 100 epochs"]
    D --> E["Save model checkpoints"]
```

- Optimizer: Adam
- Training epochs: 100
- Selected checkpoint: `model_epoch50.ckpt`
