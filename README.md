# CSE RP Deep-Learning Archetypes
This project contains a collection of deep learning problem archetypes for RNNs, CNNs, GNNs, KANs, and Transformers.
Models and archetypes (datasets) defined for each of the architectures. To allow for a fair evaluation of each model on each archetype, a translation module is included to convert each archetype into a format that can be used by each model. Finally, an evaluation module is included to evaluate the performance of each model on each archetype.

## Libraries
PyTorch
PyTorch Lightning (to easily setup training/validation/testing):
- [Training](https://lightning.ai/docs/pytorch/stable/model/train_model_basic.html)


## Architecture

### Models
The models module contains the definitions for each deep learning architecture. They follow the standard PyTorch Lightning format, with a `training_step`, `validation_step`, and `test_step` method. Each model takes in a dataset in the format of a .pt file containing a list of tuples, where each tuple contains a 1D vector of size N and a binary label (0 or 1). The models are trained to predict the binary label for each vector.

### Translation
The translation module is responsible for converting each archetype into a format that can be used by each model.
Each file contains:
* a function to translate the dataset for the archetype into a format that can be used by the model
    * the function takes in the path to the dataset and the path to save the translated dataset to
    * the function loads the dataset, translates it into a format that can be used by the model, and saves it to the specified path
    * the format of the saved dataset is a .pt file containing a list of tuples, where each tuple contains a 1D vector of size N=64 and a binary label (0 or 1)

### Data Generation
The data generation module is responsible for procedurally generating the dataset for each model. 
Each file contains:
* the corresponding Dataset class for the archetype
* a function to procedurally generate the dataset for the archetype
    * the function takes in the number of samples to generate and the path to save the generated dataset to
    * the function generates the dataset and saves it to the specified path
    * the format of the saved dataset is a .pt file containing a list of tuples, where each tuple contains a 1D vector of size N=64 a binary label (0 or 1), and a label for the vector stating what type of data it is (an enum specified in `data_generation/labels.py`)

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

### Notebooks
Marimo notebooks are included for each archetype, which include visualizations of the data and the model's performance on the archetype. They are used to analyze the performance of each model on each archetype and to gain insights into the strengths and weaknesses of each model to refine the models and archetypes for future iterations.

## Parameters
The following parameters/hyperparameters are standardized across all archetypes and the evaluation:
* `N = 64`: the size of the input vector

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
