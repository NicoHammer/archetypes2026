from dataclasses import dataclass, field


@dataclass
class DataConfig:
    input_dim: int = 64
    num_samples: int = 1024
    batch_size: int = 32
    num_workers: int = 0
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1


@dataclass
class TrainingConfig:
    min_epochs: int = 50
    max_epochs: int = 500
    early_stopping_patience: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2


@dataclass
class MLPHyperparams:
    hidden_dims: tuple[int, ...] = (64, 64)


@dataclass
class MLPConfig:
    """Tunable hyperparameters specifically for the MLP."""

    dropout: float = 0.1
    sweep: dict[int, MLPHyperparams] = field(
        default_factory=lambda: {
            10_000: MLPHyperparams(hidden_dims=(64, 64)),  # ~8.6K params
        }
    )


@dataclass
class RNNHyperparams:
    hidden_dim: int = 64
    num_layers: int = 1


@dataclass
class RNNConfig:
    """Tunable hyperparameters specifically for the RNN."""

    dropout: float = 0.1
    sweep: dict[int, RNNHyperparams] = field(
        default_factory=lambda: {
            20_000: RNNHyperparams(hidden_dim=64, num_layers=1),
        }
    )


@dataclass
class TransformerHyperparams:
    d_model: int = 32
    n_heads: int = 4
    n_layers: int = 2
    dim_feedforward: int = 64


@dataclass
class TransformerConfig:
    """Tunable hyperparameters specifically for the Transformer."""

    n_tokens: int = 8  # input_dim must be divisible by n_tokens
    dropout: float = 0.1
    sweep: dict[int, TransformerHyperparams] = field(
        default_factory=lambda: {
            20_000: TransformerHyperparams(
                d_model=32, n_heads=4, n_layers=2, dim_feedforward=64
            ),  # ~17.4K params
        }
    )


@dataclass
class GCNHyperparams:
    hidden_dims: tuple[int, ...] = (64, 64)


@dataclass
class GCNConfig:
    """Tunable hyperparameters specifically for the GCN."""

    dropout: float = 0.1
    sweep: dict[int, GCNHyperparams] = field(
        default_factory=lambda: {
            10_000: GCNHyperparams(hidden_dims=(64, 64)),  # ~8.6K params
        }
    )


@dataclass
class KANHyperparams:
    hidden_dims: tuple[int, ...] = (32, 32)
    grid_size: int = 5
    spline_order: int = 3


@dataclass
class KANConfig:
    """Tunable hyperparameters specifically for the KAN."""

    x_dim: int = 1
    y_dim: int = 1
    result_dim: int = 1
    sweep: dict[int, KANHyperparams] = field(
        default_factory=lambda: {
            50_000: KANHyperparams(
                hidden_dims=(32, 32), grid_size=5, spline_order=3
            ),  # ~31K params
        }
    )


@dataclass
class CNNHyperparams:
    # Just basic 6K variant
    hidden_dims: tuple[int, ...] = (8, 16, 32)


@dataclass
class CNNConfig:
    """Tunable hyperparameters specifically for the CNN."""

    dropout: float = 0.1
    sweep: dict[int, CNNHyperparams] = field(
        default_factory=lambda: {
            # 26 params
            2_5: CNNHyperparams(hidden_dims=(1, 1)),
            # 47 params
            5_0: CNNHyperparams(hidden_dims=(2, 1)),
            # 129 params
            1_00: CNNHyperparams(hidden_dims=(4, 2)),
            # 401 params
            5_00: CNNHyperparams(hidden_dims=(8, 4)),
            # 705 params
            1_000: CNNHyperparams(hidden_dims=(8, 8)),
            # ~6.0K
            5_000: CNNHyperparams(hidden_dims=(8, 16, 32)),
            # going above 6K not tested yet
            # Should be tested once models with fewer params can't figure out the problem archetypes
        }
    )


@dataclass
class ProjectConfig:
    """The master configuration object."""

    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    # model-specific configs
    mlp: MLPConfig = field(default_factory=MLPConfig)
    rnn: RNNConfig = field(default_factory=RNNConfig)
    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    gcn: GCNConfig = field(default_factory=GCNConfig)
    kan: KANConfig = field(default_factory=KANConfig)
    cnn: CNNConfig = field(default_factory=CNNConfig)

    @property
    def parameter_targets(self) -> list[int]:
        return [2_5, 5_0, 1_00, 5_00, 1_000, 5_000, 10_000, 20_000, 50_000, 100_000]


config = ProjectConfig()
