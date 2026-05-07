from dataclasses import dataclass, field


@dataclass
class DataConfig:  # TODO: Confirm and potentially expand data-related hyperparameters
    input_dim: int = 64
    batch_size: int = 32
    num_workers: int = 0

    # split strategy: "standard" (train/val/test) or "cross_validation"
    split_strategy: str = "standard"

    # used if split_strategy == "standard"
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1

    # used if split_strategy == "cross_validation"
    k_folds: int = 5


@dataclass
class TrainingConfig:  # TODO: Confirm and potentially expand hyperparameters
    max_epochs: int = 50
    early_stopping_patience: int = 15
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5


@dataclass
class BudgetConfig:  # TODO: Confirm and potentially expand budget-related hyperparameters
    """Global limits that NO model is allowed to exceed."""

    max_parameters: int = 50_000
    max_layers: int = 5


@dataclass
class MLPConfig:
    """Tunable hyperparameters specifically for the MLP."""

    hidden_dims: tuple[int, ...] = (64, 64)
    dropout: float = 0.1

@dataclass
class RNNConfig:
    hidden_dim: int = 64
    num_layers: int = 1
    dropout: float = 0.1

@dataclass
class TransformerConfig:
    """Tunable hyperparameters specifically for the Transformer."""

    n_tokens: int = 8      # input_dim must be divisible by n_tokens
    d_model: int = 32
    n_heads: int = 4
    n_layers: int = 2
    dim_feedforward: int = 64
    dropout: float = 0.1


@dataclass
class GCNConfig:
    """Tunable hyperparameters specifically for the GCN."""

    hidden_dims: tuple[int, ...] = (64, 64)
    dropout: float = 0.1

    # TODO: Expand this with GCN-specific hyperparameters, such as:
    # conv_type: str = "gcn"       # e.g., "gcn", "gat", "sage"
    # pooling_type: str = "mean"   # e.g., "mean", "max", "add"
    # num_heads: int = 1           # used if conv_type == "gat"


@dataclass
class KANConfig:
    """Tunable hyperparameters specifically for the KAN."""


    hidden_dims: tuple[int, ...] = (32, 32)
    # TODO: Runan - explore hyperparameters
    grid_size: int = 5
    spline_order: int = 3

    x_dim: int = 1
    y_dim: int = 1
    result_dim: int = 1


@dataclass
class ProjectConfig:
    """The master configuration object."""

    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)

    # model-specific configs
    mlp: MLPConfig = field(default_factory=MLPConfig)
    rnn: RNNConfig = field(default_factory=RNNConfig)
    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    gcn: GCNConfig = field(default_factory=GCNConfig)
    kan: KANConfig = field(default_factory=KANConfig)



config = ProjectConfig()
