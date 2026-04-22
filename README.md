# CSE RP Deep-Learning Archetypes
This project contains a collection of deep learning problem archetypes for RNNs, CNNs, GNNs, KANs, and Transformers.
Models and archetypes (datasets) defined for each of the architectures. To allow for a fair evaluation of each model on each archetype, a translation module is included to convert each archetype into a format that can be used by each model. Finally, an evaluation module is included to evaluate the performance of each model on each archetype.

## Libraries
PyTorch
PyTorch Lightning (to easily setup training/validation/testing):
- [Training](https://lightning.ai/docs/pytorch/stable/model/train_model_basic.html)


## Architecture

### Models
The models module contains the definitions for each deep learning architecture.

### Translation
The translation module is responsible for converting each archetype into a format that can be used by each model.

### Data Generation
The data generation module is responsible for procedurally generating the dataset for each model.

### Data
The data module contains the datasets for each archetype. Each dataset contains a 1D vector of size N=64 and a binary label (0 or 1), with a type for the vector stating what type of data it is. The label is one of the following enums:
```python
class Label(Enum):
    SEQUENTIAL = 0
    SPATIAL = 1
    RELATIONAL = 2
    TRANSFORMER = 3
    MATHEMATICAL = 4
```

### Evaluation
The evaluation module is used to assess the performance of each model on each archetype.
`archetype_eval.py` includes arguments to run:
* a single model on a single archetype
* a single model on all archetypes
* all models on a single archetype
* all models on all archetypes

## Parameters

## Getting it to run
Install the following dependencies using UV ([requires uv](https://docs.astral.sh/uv/getting-started/installation/)):
```bash
uv sync
uv add marimo
# activate venv
.venv\Scripts\activate
# OR Linux/MacOS: source .venv/bin/activate
```

Run the project with
```bash
uv run main.py (TODO: add arguments?)
```
