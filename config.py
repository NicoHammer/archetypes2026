from dataclasses import dataclass, field


@dataclass
class DataConfig:
    input_dim: int = 64
    num_samples: int = 1024
    test_size: int = 1024
    batch_size: int = 32
    num_workers: int = 0
    train_split: float = 0.80
    val_split: float = 0.20


@dataclass
class TrainingConfig:
    min_epochs: int = 50
    max_epochs: int = 500
    early_stopping_patience: int = 20
    min_delta: float = 1e-4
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
            50: MLPHyperparams(hidden_dims=(1,)),  # 69 params
            500: MLPHyperparams(hidden_dims=(8,)),  # 545 params
            1_000: MLPHyperparams(hidden_dims=(16,)),  # 1089 params
            2_500: MLPHyperparams(hidden_dims=(32, 16)),  # 2721 params
            5_000: MLPHyperparams(hidden_dims=(64, 16)),  # 5377 params
            10_000: MLPHyperparams(hidden_dims=(64, 64)),  # 8641 params
            20_000: MLPHyperparams(hidden_dims=(64, 64, 64)),  # ~12k params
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
            100: RNNHyperparams(hidden_dim=4),
            500: RNNHyperparams(hidden_dim=9),
            1_000: RNNHyperparams(hidden_dim=14),
            2_500: RNNHyperparams(hidden_dim=23),
            5_000: RNNHyperparams(hidden_dim=33),
            10_000: RNNHyperparams(hidden_dim=48),
            20_000: RNNHyperparams(hidden_dim=69),
        }
    )


@dataclass
class TransformerHyperparams:
    d_model: int = 32
    n_heads: int = 4
    n_layers: int = 2
    dim_feedforward: int = 64
    use_mlp: bool = True


@dataclass
class TransformerConfig:
    """Tunable hyperparameters specifically for the Transformer."""

    n_tokens: int = 16  # input_dim must be divisible by n_tokens; 16×4 = 64
    dropout: float = 0.1
    # Global default for the interactive notebook only; the sweep below decides
    # MLP on/off per-config via TransformerHyperparams.use_mlp.
    use_mlp: bool = True
    tokens_per_archetype: dict[str, int] = field(
        default_factory=lambda: {
            "sequential": 32,
            "spatial": 8,
            "relational": 8,
        }
    )
    # Depth-led sweep for the GCN/relational head-to-head: layers ≈ multi-hop
    # capacity. Param counts below measured at the relational tokenization
    # (n_tokens=8). The 150K entry is a wide-shallow control (more params, only
    # 2 hops, no MLP); the 200K 4-layer entry is the strong multi-hop candidate.
    sweep: dict[int, TransformerHyperparams] = field(
        default_factory=lambda: {
            10_000: TransformerHyperparams(
                d_model=32, n_heads=4, n_layers=1, dim_feedforward=64, use_mlp=True
            ),  # ~8.9K params — 1 layer, MLP on (weak single-hop)
            20_000: TransformerHyperparams(
                d_model=48, n_heads=4, n_layers=2, dim_feedforward=0, use_mlp=False
            ),  # ~19.5K params — attention-only
            50_000: TransformerHyperparams(
                d_model=48, n_heads=4, n_layers=2, dim_feedforward=160, use_mlp=True
            ),  # ~50.9K params — 2 layers + MLP
            100_000: TransformerHyperparams(
                d_model=64, n_heads=4, n_layers=3, dim_feedforward=128, use_mlp=True
            ),  # ~101K params — 3 layers + MLP
            150_000: TransformerHyperparams(
                d_model=128, n_heads=4, n_layers=2, dim_feedforward=0, use_mlp=False
            ),  # ~134K params — wide-shallow control (2 layers, attention-only)
            200_000: TransformerHyperparams(
                d_model=64, n_heads=4, n_layers=4, dim_feedforward=256, use_mlp=True
            ),  # ~201K params — 4 layers + MLP (multi-hop candidate)
        }
    )


@dataclass
class GCNHyperparams:
    hidden_dims: tuple[int, ...] = (64, 64)
    conv_method: str = "GCNConv"


@dataclass
class GCNConfig:
    """Tunable hyperparameters specifically for the GCN."""

    dropout: float = 0.1
    edge_dropout_prob: float = 0.0
    edge_rewire_prob: float = 0.0
    noise_std: float = 0.0
    sweep: dict[int, GCNHyperparams] = field(
        default_factory=lambda: {
            50: GCNHyperparams(hidden_dims=(8,), conv_method="GCNConv"),  # ~50 params
            100: GCNHyperparams(
                hidden_dims=(4, 4, 4), conv_method="GCNConv"
            ),  # ~ 80 params
            200: GCNHyperparams(
                hidden_dims=(8, 8, 8), conv_method="GCNConv"
            ),  # ~200 params
            500: GCNHyperparams(
                hidden_dims=(16, 16), conv_method="GCNConv"
            ),  # ~380-500 params
            1_000: GCNHyperparams(
                hidden_dims=(16, 16, 16), conv_method="GCNConv"
            ),  # ~700 params
            2_500: GCNHyperparams(
                hidden_dims=(32, 32, 32), conv_method="GCNConv"
            ),  # ~2.5K params
            5_000: GCNHyperparams(
                hidden_dims=(64, 64), conv_method="GCNConv"
            ),  # ~4.6K-5K params
            10_000: GCNHyperparams(
                hidden_dims=(64, 64, 64), conv_method="GCNConv"
            ),  # ~9K-9.3K params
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
    kernel_size: tuple[int, int] | int = 3
    kernel_size_seq: tuple[int, int] | int = (1, 3)
    channels_seq: int = 2
    pool_mode: str = "gap"
    sweep: dict[int, CNNHyperparams] = field(
        default_factory=lambda: {
            10: CNNHyperparams(hidden_dims=(1,)),
            25: CNNHyperparams(hidden_dims=(2,)),
            50: CNNHyperparams(hidden_dims=(4,)),
            100: CNNHyperparams(hidden_dims=(2, 2)),
            500: CNNHyperparams(hidden_dims=(4, 4)),
            1000: CNNHyperparams(hidden_dims=(8, 8)),
            2_500: CNNHyperparams(hidden_dims=(16, 16)),
            5_000: CNNHyperparams(hidden_dims=(16, 32)),
            10_000: CNNHyperparams(hidden_dims=(32, 32)),
            20_000: CNNHyperparams(hidden_dims=(32, 64)),
            40_000: CNNHyperparams(hidden_dims=(64, 64)),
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
    cnn: CNNConfig = field(default_factory=CNNConfig)

    @property
    def parameter_targets(self) -> list[int]:
        return [
            10,
            25,
            50,
            100,
            200,
            500,
            1_000,
            2_500,
            5_000,
            10_000,
            20_000,
            30_000,
            50_000,
            100_000,
            150_000,
            200_000,
        ]


config = ProjectConfig()
