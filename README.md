# CSE RP Deep-Learning Archetypes
This project contains a collection of deep learning problem archetypes for RNNs, CNNs, GCNs, and Transformers.
Models and archetypes (datasets) defined for each of the architectures. To allow for a fair evaluation of each model on each archetype, a translation module is included to convert each archetype into a format that can be used by each model. Finally, an evaluation module is included to evaluate the performance of each model on each archetype.

## Libraries
- PyTorch Geometric (PyG, used for GCN baseline architecture and batched graph processing)
- Lightning (PyTorch Lightning package, used for training/validation/testing)
- TorchMetrics (used for standardized metric implementations across models and archetypes)
- Pandas (used for data manipulation and analysis in notebooks)
- Matplotlib (used for data visualization in notebooks)
- skickit-learn (used for additional metrics and data processing utilities in notebooks)
- Marimo (interactive notebooks for data exploration, model diagnostics, and experiment reporting)
- networkx (used for graph visualization in notebooks)


## Architecture

### Models
The models module contains the definitions for each deep learning architecture. They follow the standard PyTorch Lightning format, with a `training_step`, `validation_step`, and `test_step` method.

Current baseline structure:
* `models/base.py` defines a shared `ArchetypeModel` base class with:
    * Dynamic task routing: supports `task_type="classification"` or `"regression"`
    * Dynamic loss functions: uses `BCEWithLogitsLoss` for classification and `MSELoss` for regression.
    * Dynamic metrics logging: uses `BinaryAccuracy` or `MeanSquaredError` via TorchMetrics depending on the archetype.
    * standardized AdamW optimizer
* `models/mlp.py` defines the MLP baseline on top of that base class.

Each model takes in a dataset in the format of a `.pt` file containing a list of tuples, where each tuple contains a 1D vector of size N and a label (binary 0/1 for classification, or a continuous float for regression).

### Translation
The translation module is responsible for converting each archetype into a format that can be used by each model.
Each file contains:
* a function to translate the dataset for the archetype into a format that can be used by the model
    * the function takes in the path to the dataset and the path to save the translated dataset to
    * the function loads the dataset, translates it into a format that can be used by the model, and saves it to the specified path
    * the format of the saved dataset is a `.pt` file containing a list of tuples, where each tuple contains a 1D vector of size N and a label (binary 0/1 for classification, or a continuous float for regression)

### Data Generation
The data generation module is responsible for procedurally generating the dataset for each model. 
Each file contains:
* the corresponding Dataset class for the archetype
* a function to procedurally generate the dataset for the archetype
    * the function takes in the path to save the generated dataset to (sample sizes are driven globally via `config.data.num_samples`)
    * the function generates the dataset and saves it to the specified path
    * the format of the saved dataset is a `.pt` file containing a list of tuples, where each tuple contains a 1D vector of size N, a label (binary 0/1 for classification, or a continuous float for regression), and a label for the vector stating what type of data it is (an enum specified in `data_generation/label.py`)

Current MLP example generator behavior:
* generated vectors are unscaled and unshifted
* labels are derived from a noisy split-sum signal
* sampling is deterministic by seed + index

### Data
The data module contains the datasets for each archetype. Each dataset contains a 1D vector of size N and a label (binary 0/1 for classification, or a continuous float for regression), with a type for the vector stating what type of data it is. The label is one of the following enums:
```python
class Label(Enum):
    DEFAULT = 0
    SEQUENTIAL = 1
    SPATIAL = 2
    RELATIONAL = 3
    TRANSFORMER = 4
```

### Configuration (`config.py`)
This project operates on a centralized configuration structure:
* **DataConfig:** Controls `input_dim`, `num_samples`, `batch_size`, and split fractions (`train_split`, `val_split`, `test_split`).
* **TrainingConfig:** Controls training boundaries (`min_epochs`, `max_epochs`, `early_stopping_patience`), learning rate, and weight decay.
* **Model Configs:** Each model (e.g., `MLPConfig`) contains a parameter `sweep` dictionary. This dictionary maps an approximate *target parameter count* (e.g., 10,000) to the specific hyperparameter sizes (e.g., `hidden_dims`, `grid_size`, `d_model`, `conv_method`) required to hit that structural capacity.

### Parameter Counting (`count_params.py`)
Because models construct their architectures dynamically based on their hyperparameter sweeps and the selected archetype, calculating the exact number of trainable parameters requires instantiating the PyTorch model.
A standalone script is provided in the root directory:
```bash
uv run python count_params.py --model all --archetype all
```
This script loops over the `sweep` dictionaries defined in `config.py` and across all supported archetypes, instantiates the corresponding Lightning module using the evaluator's build logic, and computes the exact parameter count using PyTorch. This is particularly useful because parameter counts can vary depending on the chosen archetype (for example, `GCN` adjusts its input dimensionality when evaluating the `transformer` archetype).

### Evaluation (`archetype_eval.py`)
The evaluation module is used to assess the performance of each model on each archetype over different capacities.
`archetype_eval.py` includes arguments to run:
* a single model on a single archetype for a specific parameter target
* all models on all archetypes for all available parameter sweeps

Evaluator implementation details:
* loops over the target parameter sizes defined in the configurations.
* skips model/archetype combinations or sweep targets that lack defined hyperparameter implementations gracefully.
* dynamically reads the archetype to determine the evaluation task.
* uses a Lightning `DataModule` for split + dataloaders
* dynamically switches to `torch_geometric.loader.DataLoader` when `model == "gcn"` to support batched PyG `Data` objects
* dataloader workers are controlled by `config.data.num_workers`

### Notebooks
Marimo notebooks are included for each archetype and are intended as an interactive development surface, not just reporting artifacts.

Recommended uses in this repo:
* rapid data sanity checks (shape/range/label balance) after editing generators/translators
* data visualization (histograms, distributions, label-balance plots, trend plots)
* exploratory data analysis with matplotlib and quick statistical inspection
* interactive what-if analysis with UI controls (for example, noise/sample sliders)
* model smoke tests (forward pass and output shape checks) before full training runs
* config validation (confirm notebook behavior follows `config.py` values)
* reproducibility checks (seeded generation and deterministic sample inspection)
* quick experiment loops (for example, noise sweeps and small parameter sensitivity checks) before running full evaluator matrix jobs
* side-by-side ablation comparisons (for example, hidden-dimension configurations)
* lightweight performance diagnostics (parameter count and forward-latency proxies)
* threshold and calibration diagnostics for classification behavior
* shareable experiment reports via HTML export for reviews/meetings

Suggested workflow:
1. Edit model/data code in Python modules.
2. Use the Marimo notebook to validate local assumptions quickly and generate exploratory plots.
3. Run `evaluation.archetype_eval` from CLI for full train/val/test metrics.

Common notebook experiments:
* visualize input distributions and class balance
* sweep one parameter at a time (`noise_std`, sample size, hidden dimensions)
* compare two model configurations side-by-side (quality/cost trade-off)
* run threshold sensitivity diagnostics for classifier behavior
* compare quick proxy metrics before committing to full training runs

Dataset-size comparison demo (in `notebooks/mlp_example.py`):
* set a min size, max size, and step
* run the size sweep section to execute evaluator runs for each size
* review the generated table (`num_samples`, `test_metric`, `test_loss`)
* inspect the plotted trend: dataset size vs metrics

How to interpret the plot:
* if `test_metric` improves (Accuracy goes up, or MSE goes down) and stabilizes as size grows, additional data is helping and then saturating

How to interpret the plot:
* if `test_metric` increases and stabilizes as size grows, additional data is helping and then saturating
* if `test_loss` decreases then plateaus, the current model may be near its capacity under this setup
* if curves are noisy across nearby sizes, increase epochs or run multiple seeds and compare averages
* use this as a planning tool for choosing sample sizes before expensive full-matrix runs

Run Marimo for this notebook:
```bash
uv run marimo edit notebooks/mlp_example.py
```

Export notebook output (optional):
```bash
uv run marimo export html notebooks/mlp_example.py -o notebooks/mlp_example.html
```

## Parameters
The following core parameters/hyperparameters are standardized across all archetypes and the evaluation. Check `config.py` for exact default values.
* `input_dim`: The input vector dimensionality.
* `num_samples`: The default size of generated datasets.
* `batch_size`: The batch size utilized by Lightning data loaders.
* `min_epochs` / `max_epochs`: The lower and upper bounds for the training loop.
* `early_stopping_patience`: The number of epochs without improvement before training truncates.
* Parameter Sweep Targets: Explicit hyperparameter configurations map to targets like `10_000`, `50_000`, etc., in the model's `sweep` dictionary.

## Getting it to run
Install dependencies using UV ([requires uv](https://docs.astral.sh/uv/getting-started/installation/)):
```bash
# add pandas, sk torch, torch_geometric, torchvision, torchaudio, and lightning from the CUDA 12.1 PyTorch index
uv add pandas torch torch_geometric torchvision torchaudio lightning --index-url https://download.pytorch.org/whl/cu121
# add marimo, matplotlib, networkx, and scikit-learn for notebooks
uv add marimo matplotlib networkx scikit-learn
uv sync
# activate venv
.venv\Scripts\activate
# OR Linux/MacOS: source .venv/bin/activate
```

Environment notes:
* This project currently targets Python `>=3.12`.
* `pyproject.toml` is configured to pull `torch`, `torch_geometric`, `torchvision`, and `torchaudio` from the CUDA 12.1 PyTorch index via UV sources.

### Run Evaluation
Run one or more models on a single archetype for all sweep targets (models can be specified as a space-separated list):
```bash
uv run python -m evaluation.archetype_eval --model mlp cnn --archetype mlp_example
```

Run a specific model and archetype for a single parameter sweep target:
```bash
uv run python -m evaluation.archetype_eval --model mlp --archetype mlp_example --target-params 10000
```

Run one or more models on all archetypes:
```bash
uv run python -m evaluation.archetype_eval --model mlp cnn --archetype all
```

Run all models on a single archetype:
```bash
uv run python -m evaluation.archetype_eval --model all --archetype mlp_example
```

Run all models on all archetypes:
```bash
uv run python -m evaluation.archetype_eval --model all --archetype all
```

Useful options:
```bash
# Save results to a custom CSV file (defaults to evaluation_results.csv)
uv run python -m evaluation.archetype_eval --output my_results.csv

# Configure evaluations to run over multiple seeds (e.g. 3 seeds: 42, 43, 44)
# This aggregates the statistics across runs
uv run python -m evaluation.archetype_eval --num-seeds 3 --seed 42

# Additional configuration options
uv run python -m evaluation.archetype_eval --epochs 10 --batch-size 64 --force-regenerate --accelerator cpu
```

### Evaluation Statistics & Output Format
When running evaluations, runs with `"skipped"` status are automatically omitted from both the printed summary and the output CSV. Successful runs are aggregated by `(model, archetype, target_params)` across all seeds to compute:
* **Mean**: The average test loss and test metric value.
* **Standard Deviation**: The sample standard deviation (Bessel's corrected, $N-1$ degrees of freedom).
* **Upper and Lower Bounds**: The maximum and minimum values observed across the runs.

All numeric values in the CSV table (including aggregated statistics, FLOPs, and parameter counts) are formatted as follows:
* **Scientific Notation** if their exponent exceeds 2 in magnitude (e.g., `1.000e+03`, `8.641e+03`, `6.518e-03`).
* **Standard Notation** rounded to 3 decimal places otherwise (e.g., `0.010`, `0.695`, `100`).

Trainer behavior:
* Training continues for at least `min_epochs`.
* Early stopping monitors `val_loss`.
* Best-checkpoint evaluation is enabled (`ckpt_path="best"`).
* Checkpoints and logs are written under the `logs/` directory.

### Parameter Diagnostics
Each file contains:
* a function to translate the dataset for the archetype into a format that can be used by the model
    * the function takes in the path to the dataset and the path to save the translated dataset to
    * the function loads the dataset, translates it into a format that can be used by the model, and saves it to the specified path
    * the format of the saved dataset is a `.pt` file containing a list of tuples, where each tuple contains a 1D vector of size N and a label (binary 0/1 for classification, or a continuous float for regression)

### Data Generation
The data generation module is responsible for procedurally generating the dataset for each model. 
Each file contains:
* the corresponding Dataset class for the archetype
* a function to procedurally generate the dataset for the archetype
    * the function takes in the path to save the generated dataset to (sample sizes are driven globally via `config.data.num_samples`)
    * the function generates the dataset and saves it to the specified path
    * the format of the saved dataset is a `.pt` file containing a list of tuples, where each tuple contains a 1D vector of size N, a label (binary 0/1 for classification, or a continuous float for regression), and a label for the vector stating what type of data it is (an enum specified in `data_generation/label.py`)

Current MLP example generator behavior:
* generated vectors are unscaled and unshifted
* labels are derived from a noisy split-sum signal
* sampling is deterministic by seed + index

### Data
The data module contains the datasets for each archetype. Each dataset contains a 1D vector of size N and a label (binary 0/1 for classification, or a continuous float for regression), with a type for the vector stating what type of data it is. The label is one of the following enums:
```python
class Label(Enum):
    DEFAULT = 0
    SEQUENTIAL = 1
    SPATIAL = 2
    RELATIONAL = 3
    TRANSFORMER = 4
```

### Configuration (`config.py`)
This project operates on a centralized configuration structure:
* **DataConfig:** Controls `input_dim`, `num_samples`, `batch_size`, and split fractions (`train_split`, `val_split`, `test_split`).
* **TrainingConfig:** Controls training boundaries (`min_epochs`, `max_epochs`, `early_stopping_patience`), learning rate, and weight decay.
* **Model Configs:** Each model (e.g., `MLPConfig`) contains a parameter `sweep` dictionary. This dictionary maps an approximate *target parameter count* (e.g., 10,000) to the specific hyperparameter sizes (e.g., `hidden_dims`, `grid_size`, `d_model`, `conv_method`) required to hit that structural capacity.

### Parameter Counting (`count_params.py`)
Because models construct their architectures dynamically based on their hyperparameter sweeps and the selected archetype, calculating the exact number of trainable parameters requires instantiating the PyTorch model.
A standalone script is provided in the root directory:
```bash
uv run python count_params.py
```
This script loops over the `sweep` dictionaries defined in `config.py` and across all supported archetypes, instantiates the corresponding Lightning module using the evaluator's build logic, and computes the exact parameter count using PyTorch. This is particularly useful because parameter counts can vary depending on the chosen archetype (for example, `GCN` adjusts its input dimensionality when evaluating the `transformer` archetype).

### Evaluation (`archetype_eval.py`)
The evaluation module is used to assess the performance of each model on each archetype over different capacities.
`archetype_eval.py` includes arguments to run:
* a single model on a single archetype for a specific parameter target
* all models on all archetypes for all available parameter sweeps

Evaluator implementation details:
* loops over the target parameter sizes defined in the configurations.
* skips model/archetype combinations or sweep targets that lack defined hyperparameter implementations gracefully.
* dynamically reads the archetype to determine the evaluation task.
* uses a Lightning `DataModule` for split + dataloaders
* dynamically switches to `torch_geometric.loader.DataLoader` when `model == "gcn"` to support batched PyG `Data` objects
* dataloader workers are controlled by `config.data.num_workers`

### Notebooks
Marimo notebooks are included for each archetype and are intended as an interactive development surface, not just reporting artifacts.

Recommended uses in this repo:
* rapid data sanity checks (shape/range/label balance) after editing generators/translators
* data visualization (histograms, distributions, label-balance plots, trend plots)
* exploratory data analysis with matplotlib and quick statistical inspection
* interactive what-if analysis with UI controls (for example, noise/sample sliders)
* model smoke tests (forward pass and output shape checks) before full training runs
* config validation (confirm notebook behavior follows `config.py` values)
* reproducibility checks (seeded generation and deterministic sample inspection)
* quick experiment loops (for example, noise sweeps and small parameter sensitivity checks) before running full evaluator matrix jobs
* side-by-side ablation comparisons (for example, hidden-dimension configurations)
* lightweight performance diagnostics (parameter count and forward-latency proxies)
* threshold and calibration diagnostics for classification behavior
* shareable experiment reports via HTML export for reviews/meetings

Suggested workflow:
1. Edit model/data code in Python modules.
2. Use the Marimo notebook to validate local assumptions quickly and generate exploratory plots.
3. Run `evaluation.archetype_eval` from CLI for full train/val/test metrics.

Common notebook experiments:
* visualize input distributions and class balance
* sweep one parameter at a time (`noise_std`, sample size, hidden dimensions)
* compare two model configurations side-by-side (quality/cost trade-off)
* run threshold sensitivity diagnostics for classifier behavior
* compare quick proxy metrics before committing to full training runs

Dataset-size comparison demo (in `notebooks/mlp_example.py`):
* set a min size, max size, and step
* run the size sweep section to execute evaluator runs for each size
* review the generated table (`num_samples`, `test_metric`, `test_loss`)
* inspect the plotted trend: dataset size vs metrics

How to interpret the plot:
* if `test_metric` improves (Accuracy goes up, or MSE goes down) and stabilizes as size grows, additional data is helping and then saturating

How to interpret the plot:
* if `test_metric` increases and stabilizes as size grows, additional data is helping and then saturating
* if `test_loss` decreases then plateaus, the current model may be near its capacity under this setup
* if curves are noisy across nearby sizes, increase epochs or run multiple seeds and compare averages
* use this as a planning tool for choosing sample sizes before expensive full-matrix runs

Run Marimo for this notebook:
```bash
uv run marimo edit notebooks/mlp_example.py
```

Export notebook output (optional):
```bash
uv run marimo export html notebooks/mlp_example.py -o notebooks/mlp_example.html
```

## Parameters
The following core parameters/hyperparameters are standardized across all archetypes and the evaluation. Check `config.py` for exact default values.
* `input_dim`: The input vector dimensionality.
* `num_samples`: The default size of generated datasets.
* `batch_size`: The batch size utilized by Lightning data loaders.
* `min_epochs` / `max_epochs`: The lower and upper bounds for the training loop.
* `early_stopping_patience`: The number of epochs without improvement before training truncates.
* Parameter Sweep Targets: Explicit hyperparameter configurations map to targets like `10_000`, `50_000`, etc., in the model's `sweep` dictionary.

## Getting it to run
Install dependencies using UV ([requires uv](https://docs.astral.sh/uv/getting-started/installation/)):
```bash
# add pandas, sk torch, torch_geometric, torchvision, torchaudio, and lightning from the CUDA 12.1 PyTorch index
uv add pandas torch torch_geometric torchvision torchaudio lightning --index-url https://download.pytorch.org/whl/cu121
# add marimo, matplotlib, networkx, and scikit-learn for notebooks
uv add marimo matplotlib networkx scikit-learn
uv sync
# activate venv
.venv\Scripts\activate
# OR Linux/MacOS: source .venv/bin/activate
```

Environment notes:
* This project currently targets Python `>=3.12`.
* `pyproject.toml` is configured to pull `torch`, `torch_geometric`, `torchvision`, and `torchaudio` from the CUDA 12.1 PyTorch index via UV sources.

### Run Evaluation
Run one or more models on a single archetype for all sweep targets (models can be specified as a space-separated list):
```bash
uv run python -m evaluation.archetype_eval --model mlp cnn --archetype mlp_example
```

Run a specific model and archetype for a single parameter sweep target:
```bash
uv run python -m evaluation.archetype_eval --model mlp --archetype mlp_example --target-params 10000
```

Run one or more models on all archetypes:
```bash
uv run python -m evaluation.archetype_eval --model mlp cnn --archetype all
```

Run all models on a single archetype:
```bash
uv run python -m evaluation.archetype_eval --model all --archetype mlp_example
```

Run all models on all archetypes:
```bash
uv run python -m evaluation.archetype_eval --model all --archetype all
```

Useful options:
```bash
# Save results to a custom CSV file (defaults to evaluation_results.csv)
uv run python -m evaluation.archetype_eval --output my_results.csv

# Configure evaluations to run over multiple seeds (e.g. 3 seeds: 42, 43, 44)
# This aggregates the statistics across runs
uv run python -m evaluation.archetype_eval --num-seeds 3 --seed 42

# Additional configuration options
uv run python -m evaluation.archetype_eval --epochs 10 --batch-size 64 --force-regenerate --accelerator cpu
```

### Evaluation Statistics & Output Format
When running evaluations, runs with `"skipped"` status are automatically omitted from both the printed summary and the output CSV. Successful runs are aggregated by `(model, archetype, target_params)` across all seeds to compute:
* **Mean**: The average test loss and test metric value.
* **Standard Deviation**: The sample standard deviation (Bessel's corrected, $N-1$ degrees of freedom).
* **Upper and Lower Bounds**: The maximum and minimum values observed across the runs.

All numeric values in the CSV table (including aggregated statistics, FLOPs, and parameter counts) are formatted as follows:
* **Scientific Notation** if their exponent exceeds 2 in magnitude (e.g., `1.000e+03`, `8.641e+03`, `6.518e-03`).
* **Standard Notation** rounded to 3 decimal places otherwise (e.g., `0.010`, `0.695`, `100`).

Trainer behavior:
* Training continues for at least `min_epochs`.
* Early stopping monitors `val_loss`.
* Best-checkpoint evaluation is enabled (`ckpt_path="best"`).
* Checkpoints and logs are written under the `logs/` directory.

### Parameter Diagnostics
Count parameters for all models based on their sweep configuration for a specific archetype:
```bash
uv run python count_params.py --model all --archetype relational
```

Or calculate parameter counts across all supported archetypes dynamically:
```bash
uv run python count_params.py --model all --archetype all
```

You can also filter the output to only show configurations targeting a specific parameter count:
```bash
uv run python count_params.py --model all --archetype all --target-params 10000
```
