from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import threading
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import lightning.pytorch as pl
import pandas as pd
import torch
from joblib import Parallel, delayed
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torch_geometric.loader import DataLoader as PyGDataLoader

from config import config
from data_generation.cnn_gen import generate_cnn_dataset
from data_generation.gcn_gen import generate_gcn_dataset
from data_generation.mlp_example_gen import (
    MLPExampleDataset,
    generate_mlp_example_dataset,
)
from data_generation.pairwise_dir_gen import (
    PairwiseDirectionDataset,
    generate_pairwise_dir_dataset,
)
from data_generation.rnn_gen import RNNDataset
from data_generation.transformer_gen import (
    TransformerDataset,
    generate_transformer_dataset,
)
from data_generation.xor_gen import XORDataset, generate_xor_dataset
from models.cnn import CNN, SimpleCNN
from models.gcn import GCN
from models.mlp import MLP
from models.rnn import RNN
from models.transformer import Transformer
from translation.to_cnn import translate_cnn_dataset
from translation.to_gcn import translate_gcn_dataset
from translation.to_mlp_example import translate_mlp_example_dataset
from translation.to_transformer import translate_transformer_dataset

warnings.filterwarnings("ignore", message=".*isinstance\\(treespec.*")
warnings.filterwarnings("ignore", message=".*weights_only=False.*")
torch.set_float32_matmul_precision("medium")

MODEL_CHOICES = ["mlp", "cnn", "gcn", "rnn", "transformer", "all"]

ARCHETYPE_CHOICES = [
    "mlp_example",
    "sequential",
    "spatial",
    "relational",
    "transformer",
    "xor",
    "pairwise",
    "mathematical",
    "all",
]

SUPPORTED_MODEL_ARCHETYPE = {
    ("mlp", "transformer"),
    ("mlp", "spatial"),
    ("mlp", "mlp_example"),
    ("mlp", "sequential"),
    ("mlp", "relational"),
    ("cnn", "spatial"),
    ("cnn", "sequential"),
    ("cnn", "mlp_example"),
    ("cnn", "relational"),
    ("gcn", "mlp_example"),
    ("gcn", "sequential"),
    ("gcn", "spatial"),
    ("gcn", "relational"),
    ("gcn", "transformer"),
    ("transformer", "mlp_example"),
    ("transformer", "transformer"),
    ("transformer", "sequential"),
    ("transformer", "spatial"),
    ("transformer", "relational"),
    ("rnn", "sequential"),
    ("rnn", "spatial"),
    ("rnn", "relational"),
    ("rnn", "transformer"),
    ("rnn", "mlp_example"),
    ("mlp", "xor"),
    ("transformer", "xor"),
    ("mlp", "pairwise"),
    ("transformer", "pairwise"),
    # all models on mlp_example (negative control)
    ("rnn", "mlp_example"),
    ("kan", "mlp_example"),
    ("gcn", "mlp_example"),
    # all models on pairwise (main experiment)
    ("cnn", "pairwise"),
    ("rnn", "pairwise"),
    ("kan", "pairwise"),
    ("gcn", "pairwise"),
    # all models on transformer/KV-lookup
    ("cnn", "transformer"),
    ("rnn", "transformer"),
    ("kan", "transformer"),
    ("gcn", "transformer"),
    # all models on xor
    ("cnn", "xor"),
    ("rnn", "xor"),
    ("kan", "xor"),
    ("gcn", "xor"),
}


class TupleDataset(Dataset):
    """Dataset wrapper for list[tuple[tensor, label]] loaded from .pt files."""

    def __init__(self, samples: list[tuple[torch.Tensor, int]]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = self.samples[idx]
        x_tensor = torch.as_tensor(x, dtype=torch.float32)
        y_tensor = torch.as_tensor(y, dtype=torch.float32)
        return x_tensor, y_tensor


class _GenerativeRawDataset(Dataset):
    """Wraps a lazy archetype dataset, applying trivial translation per item."""

    def __init__(self, raw_dataset: Dataset) -> None:
        self.raw = raw_dataset

    def __len__(self) -> int:
        return len(self.raw)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        item = self.raw[idx]
        x = torch.as_tensor(item[0], dtype=torch.float32).flatten()
        y = torch.as_tensor(int(item[1]), dtype=torch.float32)
        return x, y


class GenerativeDataModule(pl.LightningDataModule):
    """DataModule that pre-generates unique training data for every epoch.

    All training samples (train_size * max_epochs) are created once in
    setup(). Each epoch slices its own chunk so the model never reuses
    samples, but there is no per-epoch regeneration overhead.

    Val and test sets use separate seed ranges and are fixed across epochs.

    Only supports models with trivial translation (flatten + int label):
    transformer, mlp, rnn.
    """

    _DATASET_CLASSES: dict[str, type[Dataset]] = {
        "mlp_example": MLPExampleDataset,
        "transformer": TransformerDataset,
        "xor": XORDataset,
        "pairwise": PairwiseDirectionDataset,
        "sequential": RNNDataset,
    }

    _TRIVIAL_MODELS = {"transformer", "mlp", "rnn"}

    def __init__(
        self,
        archetype: str,
        model_name: str,
        train_size: int,
        max_epochs: int,
        val_size: int,
        test_size: int,
        batch_size: int,
        base_seed: int = 42,
    ) -> None:
        super().__init__()
        if archetype not in self._DATASET_CLASSES:
            raise ValueError(
                f"Generative mode not supported for archetype '{archetype}'. "
                f"Supported: {sorted(self._DATASET_CLASSES)}"
            )
        if model_name not in self._TRIVIAL_MODELS:
            raise ValueError(
                f"Generative mode not supported for model '{model_name}'. "
                f"Supported: {sorted(self._TRIVIAL_MODELS)}"
            )
        self.archetype = archetype
        self.model_name = model_name
        self.train_size = train_size
        self.max_epochs = max_epochs
        self.val_size = val_size
        self.test_size = test_size
        self.batch_size = batch_size
        self.base_seed = base_seed
        self._dataset_cls = self._DATASET_CLASSES[archetype]
        self.train_ds: TupleDataset | None = None
        self.val_ds: TupleDataset | None = None
        self.test_ds: TupleDataset | None = None

    def _make_dataset(self, size: int, seed: int) -> TupleDataset:
        print(f"Pre-generating {size} samples (seed={seed}) for '{self.archetype}'...")
        raw = self._dataset_cls(size=size, seed=seed)
        samples = []
        for i in range(size):
            item = raw[i]
            x = torch.as_tensor(item[0], dtype=torch.float32).flatten()
            y = torch.as_tensor(int(item[1]), dtype=torch.float32)
            samples.append((x, y))
        return TupleDataset(samples)

    def setup(self, stage: str | None = None) -> None:
        if self.train_ds is None:
            self.train_ds = self._make_dataset(
                self.train_size * self.max_epochs, self.base_seed
            )
        if self.val_ds is None:
            self.val_ds = self._make_dataset(self.val_size, self.base_seed + 10**9)
        if self.test_ds is None:
            self.test_ds = self._make_dataset(
                self.test_size, self.base_seed + 2 * 10**9
            )

    def train_dataloader(self) -> DataLoader:
        epoch = self.trainer.current_epoch
        start = epoch * self.train_size
        end = start + self.train_size
        epoch_ds = Subset(self.train_ds, range(start, end))
        return DataLoader(
            epoch_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=config.data.num_workers,
            persistent_workers=config.data.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=config.data.num_workers,
            persistent_workers=config.data.num_workers > 0,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=config.data.num_workers,
            persistent_workers=config.data.num_workers > 0,
        )


class ArchetypeDataModule(pl.LightningDataModule):
    """LightningDataModule that handles split and DataLoader creation."""

    def __init__(
        self,
        translated_dataset_path: Path,
        batch_size: int,
        seed: int,
        model_name: str,
        translated_test_path: Path | None = None,
    ) -> None:
        super().__init__()
        self.translated_dataset_path = translated_dataset_path
        self.translated_test_path = translated_test_path
        self.batch_size = batch_size
        self.seed = seed
        self.model_name = model_name
        self.train_ds: Dataset | list | None = None
        self.val_ds: Dataset | list | None = None
        self.test_ds: Dataset | list | None = None

    def setup(self, stage: str | None = None) -> None:
        if (
            self.train_ds is not None
            and self.val_ds is not None
            and self.test_ds is not None
        ):
            return

        if self.translated_test_path is not None:
            # Load main train/val samples
            main_samples = torch.load(self.translated_dataset_path, weights_only=False)
            # Load separate unseen test samples
            test_samples = torch.load(self.translated_test_path, weights_only=False)

            if self.model_name == "gcn":
                train_val_dataset = main_samples
                test_dataset = test_samples
            else:
                train_val_dataset = TupleDataset(main_samples)
                test_dataset = TupleDataset(test_samples)

            dataset_len = len(train_val_dataset)
            if dataset_len < 2:
                raise ValueError("Need at least 2 samples to split into train/val.")

            generator = torch.Generator().manual_seed(self.seed)

            train_size = max(1, int(dataset_len * config.data.train_split))
            val_size = dataset_len - train_size

            self.train_ds, self.val_ds = random_split(
                train_val_dataset, [train_size, val_size], generator=generator
            )
            self.test_ds = test_dataset
        else:
            # Standard train/val/test split from a single dataset
            samples = torch.load(self.translated_dataset_path, weights_only=False)
            if self.model_name == "gcn":
                dataset = samples
            else:
                dataset = TupleDataset(samples)

            dataset_len = len(dataset)
            if dataset_len < 3:
                raise ValueError(
                    "Need at least 3 samples to split into train/val/test."
                )

            generator = torch.Generator().manual_seed(self.seed)

            train_size = max(1, int(dataset_len * config.data.train_split))
            val_size = max(1, int(dataset_len * config.data.val_split))
            remaining = dataset_len - train_size - val_size

            if remaining <= 0:
                deficit = 1 - remaining
                trim_train = min(deficit, max(0, train_size - 1))
                train_size -= trim_train
                deficit -= trim_train
                if deficit > 0:
                    trim_val = min(deficit, max(0, val_size - 1))
                    val_size -= trim_val
                    deficit -= trim_val
                if deficit > 0:
                    raise ValueError(
                        "Dataset split configuration leaves no room for test set. "
                        "Increase dataset size or adjust train/val split."
                    )
                remaining = dataset_len - train_size - val_size

            test_size = remaining
            self.train_ds, self.val_ds, self.test_ds = random_split(
                dataset, [train_size, val_size, test_size], generator=generator
            )

    def train_dataloader(self) -> DataLoader:
        if self.train_ds is None:
            raise RuntimeError(
                "DataModule.setup must run before requesting dataloaders."
            )

        DataLoaderClass = DataLoader
        if self.model_name == "gcn":
            DataLoaderClass = PyGDataLoader

        return DataLoaderClass(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=config.data.num_workers,
            persistent_workers=config.data.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        if self.val_ds is None:
            raise RuntimeError(
                "DataModule.setup must run before requesting dataloaders."
            )

        DataLoaderClass = DataLoader
        if self.model_name == "gcn":
            DataLoaderClass = PyGDataLoader

        return DataLoaderClass(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=config.data.num_workers,
            persistent_workers=config.data.num_workers > 0,
        )

    def test_dataloader(self) -> DataLoader:
        if self.test_ds is None:
            raise RuntimeError(
                "DataModule.setup must run before requesting dataloaders."
            )

        DataLoaderClass = DataLoader
        if self.model_name == "gcn":
            DataLoaderClass = PyGDataLoader

        return DataLoaderClass(
            self.test_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=config.data.num_workers,
            persistent_workers=config.data.num_workers > 0,
        )


@dataclass
class EvalResult:
    model: str
    archetype: str
    target_params: int
    trainable_params: int | None = None
    status: str | None = None
    test_loss: float | None = None
    test_metric: float | None = None
    note: str | None = None
    model_obj: pl.LightningModule | None = None
    metrics_df: pd.DataFrame | None = None
    inference_flops: int | None = None
    training_flops: int | None = None


class _GatedEarlyStopping(EarlyStopping):
    """Early stopping that only activates after val_metric reaches a threshold."""

    def __init__(self, min_val_metric: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.min_val_metric = min_val_metric

    def _should_skip_check(self, trainer: pl.Trainer) -> bool:
        if self.min_val_metric <= 0.0:
            return super()._should_skip_check(trainer)
        logs = trainer.callback_metrics
        current_metric = logs.get("val_metric")
        if current_metric is None or float(current_metric) < self.min_val_metric:
            return True
        return super()._should_skip_check(trainer)


def _get_trainer_callbacks(
    min_val_metric: float = 0.0,
    patience: int | None = None,
) -> list[pl.Callback]:
    """Create callbacks for early stopping and best-checkpoint tracking."""
    eff_patience = (
        patience if patience is not None else config.training.early_stopping_patience
    )
    return [
        _GatedEarlyStopping(
            min_val_metric=min_val_metric,
            monitor="val_loss",
            patience=eff_patience,
            min_delta=config.training.min_delta,
            mode="min",
        ),
        ModelCheckpoint(
            monitor="val_loss",
            mode="min",
            save_top_k=1,
            save_last=False,
            filename="best-{epoch:02d}-{val_loss:.4f}",
        ),
    ]


def _build_model(
    model_name: str, task_type: str, target_params: int, archetype: str
) -> pl.LightningModule:
    if model_name == "mlp":
        hyperparams = config.mlp.sweep[target_params]
        model = MLP(
            input_dim=config.data.input_dim,
            hidden_dims=hyperparams.hidden_dims,
            dropout=config.mlp.dropout,
            learning_rate=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            task_type=task_type,
        )

    elif model_name == "transformer":
        hyperparams = config.transformer.sweep[target_params]
        # Determine token count based on archetype semantic structure
        if archetype == "sequential":
            n_tokens = 32
        elif archetype == "spatial":
            n_tokens = 8
        elif archetype == "relational":
            n_tokens = 8
        else:
            n_tokens = config.transformer.n_tokens

        model = Transformer(
            input_dim=config.data.input_dim,
            n_tokens=n_tokens,
            d_model=hyperparams.d_model,
            n_heads=hyperparams.n_heads,
            n_layers=hyperparams.n_layers,
            dim_feedforward=hyperparams.dim_feedforward,
            dropout=config.transformer.dropout,
            learning_rate=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            use_mlp=config.transformer.use_mlp,
        )

    elif model_name == "cnn":
        hyperparams = config.cnn.sweep[target_params]

        channels = 1
        kernel_size = config.cnn.kernel_size

        if archetype == "sequential":
            channels = config.cnn.channels_seq
            # Height = 1, so need to adjust kernel. Otherwise it doesn't work
            kernel_size = config.cnn.kernel_size_seq

        if archetype == "spatial":
            # Simpler CNN optimised for a 8x8 spatial grid task
            model = SimpleCNN(
                in_channels=channels,
                dropout=config.cnn.dropout,
                learning_rate=config.training.learning_rate,
                weight_decay=config.training.weight_decay,
                task_type=task_type,
                hidden_dims=hyperparams.hidden_dims,
            )
        else:
            # complex CNN optimised for bigger grids (e.g. 16x16 for the graph problem)
            # Or other more complex datasets
            model = CNN(
                in_channels=channels,
                dropout=config.cnn.dropout,
                learning_rate=config.training.learning_rate,
                weight_decay=config.training.weight_decay,
                task_type=task_type,
                hidden_dims=hyperparams.hidden_dims,
                kernel_size=kernel_size,
            )

    elif model_name == "gcn":
        hyperparams = config.gcn.sweep[target_params]

        if archetype == "transformer":
            node_dim = config.data.input_dim // config.transformer.n_tokens
        elif archetype == "sequential":
            node_dim = 2
        elif archetype == "mlp_example":
            node_dim = config.data.input_dim
        else:
            node_dim = 1

        model = GCN(
            node_dim=node_dim,
            hidden_dims=hyperparams.hidden_dims,
            dropout=config.gcn.dropout,
            learning_rate=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            task_type=task_type,
        )

    elif model_name == "rnn":
        hyperparams = config.rnn.sweep[target_params]
        model = RNN(
            input_dim=config.data.input_dim,
            hidden_dim=hyperparams.hidden_dim,
            num_layers=hyperparams.num_layers,
            dropout=config.rnn.dropout,
            learning_rate=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            task_type=task_type,
            archetype=archetype,
        )

    else:
        raise NotImplementedError(f"Model '{model_name}' is not implemented yet.")

    if model_name in ("mlp", "transformer"):
        model.example_input_array = torch.randn(1, config.data.input_dim)
    elif model_name == "rnn":
        model.example_input_array = torch.randn(1, model.seq_len, model.input_size)
    elif model_name == "cnn":
        if archetype == "sequential":
            seq_len = 32
            model.example_input_array = torch.randn(1, 2, 1, seq_len)
        else:
            grid_size = 8
            model.example_input_array = torch.randn(1, 1, grid_size, grid_size)
    elif model_name == "gcn":
        dummy_x = torch.randn(2, node_dim)
        dummy_edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        dummy_edge_weight = torch.randn(2)
        dummy_batch = torch.zeros(2, dtype=torch.long)
        model.example_input_array = (
            dummy_x,
            dummy_edge_index,
            dummy_edge_weight,
            dummy_batch,
        )

    return model


def _ensure_translated_dataset(
    model_name: str,
    archetype: str,
    force_regenerate: bool,
    seed: int,
    num_samples: int,
) -> Path:
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    total_samples = config.data.num_samples + config.data.test_size

    # 1. Generation (driven by archetype)
    orig_num_samples = config.data.num_samples
    try:
        config.data.num_samples = num_samples

        if archetype == "mlp_example":
            raw_path = data_dir / f"mlp_example_raw_seed{seed}.pt"
            if force_regenerate or not raw_path.exists():
                generate_mlp_example_dataset(
                    save_path=raw_path, n=config.data.input_dim, seed=seed
                )
        elif archetype == "relational":
            raw_path = data_dir / f"relational_raw_seed{seed}.pt"
            if force_regenerate or not raw_path.exists():
                generate_gcn_dataset(
                    save_path=raw_path, n=config.data.input_dim, seed=seed
                )
        elif archetype == "spatial":
            raw_path = data_dir / f"spatial_raw_seed{seed}.pt"
            if force_regenerate or not raw_path.exists():
                generate_cnn_dataset(
                    save_path=raw_path, n=config.data.input_dim, seed=seed
                )
        elif archetype == "transformer":
            raw_path = data_dir / f"transformer_raw_seed{seed}.pt"
            if force_regenerate or not raw_path.exists():
                generate_transformer_dataset(
                    save_path=raw_path,
                    num_samples=num_samples,
                    n=config.data.input_dim,
                    seed=seed,
                )
        elif archetype == "sequential":
            raw_path = data_dir / f"rnn_raw_seed{seed}.pt"
            if force_regenerate or not raw_path.exists():
                from data_generation.rnn_gen import generate_rnn_dataset

                generate_rnn_dataset(
                    num_samples=num_samples,
                    save_path=raw_path,
                    n=config.data.input_dim,
                    seed=seed,
                )
        elif archetype == "xor":
            raw_path = data_dir / f"xor_raw_seed{seed}.pt"
            if force_regenerate or not raw_path.exists():
                generate_xor_dataset(
                    num_samples=num_samples, save_path=raw_path, n=config.data.input_dim
                )
        elif archetype == "pairwise":
            raw_path = data_dir / f"pairwise_raw_seed{seed}.pt"
            if force_regenerate or not raw_path.exists():
                generate_pairwise_dir_dataset(
                    num_samples=num_samples, save_path=raw_path, n=config.data.input_dim
                )
        elif archetype == "mathematical":
            raw_path = data_dir / f"mathematical_raw_seed{seed}.pt"
            if force_regenerate or not raw_path.exists():
                generate_kan_dataset(
                    save_path=raw_path,
                    seed=seed,
                    x_dim=config.kan.x_dim,
                    y_dim=config.kan.y_dim,
                    result_dim=config.kan.result_dim,
                )
        else:
            raise NotImplementedError(
                f"Generation for archetype '{archetype}' is not implemented yet."
            )
    finally:
        config.data.num_samples = orig_num_samples

    # 2. Translation (driven by model and archetype)
    translated_path = (
        data_dir / f"{archetype}_to_{model_name}_samples{total_samples}_seed{seed}.pt"
    )

    if force_regenerate or not translated_path.exists():
        if model_name == "mlp":
            translate_mlp_example_dataset(
                source_path=raw_path, target_path=translated_path
            )
        elif model_name == "gcn":
            translate_gcn_dataset(source_path=raw_path, target_path=translated_path)
        elif model_name == "cnn":
            translate_cnn_dataset(source_path=raw_path, target_path=translated_path)
        elif model_name == "transformer":
            translate_transformer_dataset(
                source_path=raw_path, target_path=translated_path
            )
        elif model_name == "rnn":
            from translation.to_rnn import translate_rnn_dataset

            translate_rnn_dataset(source_path=raw_path, target_path=translated_path)
        elif model_name == "kan":
            try:
                from translation.to_kan import translate_kan_dataset

                translate_kan_dataset(source_path=raw_path, target_path=translated_path)
            except ImportError:
                import shutil

                shutil.copy(raw_path, translated_path)
        else:
            raise NotImplementedError(
                f"Translation to model '{model_name}' is not implemented yet."
            )

    return translated_path


def _ensure_translated_test_dataset(
    model_name: str,
    archetype: str,
    force_regenerate: bool,
    seed: int,
) -> Path:
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    raw_path = data_dir / f"{archetype}_test_raw.pt"
    translated_path = data_dir / f"{archetype}_test_to_{model_name}.pt"

    test_seed = seed + 2 * 10**9
    test_size = 2048

    if force_regenerate or not translated_path.exists() or not raw_path.exists():
        orig_samples = config.data.num_samples
        config.data.num_samples = test_size

        try:
            # 1. Generation (driven by archetype)
            if archetype == "mlp_example":
                generate_mlp_example_dataset(
                    save_path=raw_path, n=config.data.input_dim, seed=test_seed
                )
            elif archetype == "relational":
                generate_gcn_dataset(
                    save_path=raw_path, n=config.data.input_dim, seed=test_seed
                )
            elif archetype == "spatial":
                generate_cnn_dataset(
                    save_path=raw_path, n=config.data.input_dim, seed=test_seed
                )
            # TODO: Runan - support for multi dim KAN
            elif archetype == "mathematical":
                generate_kan_dataset(
                    save_path=raw_path,
                    seed=test_seed,
                    x_dim=config.kan.x_dim,
                    y_dim=config.kan.y_dim,
                    result_dim=config.kan.result_dim,
                )
            elif archetype == "transformer":
                generate_transformer_dataset(
                    save_path=raw_path, n=config.data.input_dim, seed=test_seed
                )
            elif archetype == "sequential":
                from data_generation.rnn_gen import generate_rnn_dataset

                generate_rnn_dataset(
                    num_samples=test_size, save_path=raw_path, seed=test_seed
                )
            elif archetype == "xor":
                generate_xor_dataset(
                    save_path=raw_path, n=config.data.input_dim, seed=test_seed
                )
            elif archetype == "pairwise":
                generate_pairwise_dir_dataset(
                    save_path=raw_path, n=config.data.input_dim, seed=test_seed
                )
            else:
                raise NotImplementedError(
                    f"Generation for archetype '{archetype}' is not implemented yet."
                )

            # 2. Translation (driven by model and archetype)
            if model_name == "mlp":
                translate_mlp_example_dataset(
                    source_path=raw_path, target_path=translated_path
                )
            elif model_name == "gcn":
                translate_gcn_dataset(source_path=raw_path, target_path=translated_path)
            elif model_name == "cnn":
                translate_cnn_dataset(source_path=raw_path, target_path=translated_path)
            elif model_name == "kan":
                translate_kan_dataset(source_path=raw_path, target_path=translated_path)
            elif model_name == "transformer":
                translate_transformer_dataset(
                    source_path=raw_path, target_path=translated_path
                )
            elif model_name == "rnn":
                from translation.to_rnn import translate_rnn_dataset

                translate_rnn_dataset(source_path=raw_path, target_path=translated_path)
            else:
                raise NotImplementedError(
                    f"Translation to model '{model_name}' is not implemented yet."
                )
        finally:
            config.data.num_samples = orig_samples

    return translated_path


def evaluate_pair(
    model_name: str,
    archetype: str,
    target_params: int,
    epochs: int,
    batch_size: int,
    seed: int,
    force_regenerate: bool,
    force_retrain: bool = False,
    accelerator: str = "auto",
    multi_threaded: bool = False,
    min_val_metric: float = 0.0,
    patience: int | None = None,
    generative: bool = False,
    val_size: int = 4096,
    test_size: int = 4096,
) -> EvalResult:
    pl.seed_everything(seed, workers=True)

    if (model_name, archetype) not in SUPPORTED_MODEL_ARCHETYPE:
        return EvalResult(
            model=model_name,
            archetype=archetype,
            target_params=target_params,
            status="skipped",
            note="Skeleton placeholder: model/archetype support not implemented yet.",
        )

    model_config = getattr(config, model_name, None)
    if model_config and target_params not in model_config.sweep:
        return EvalResult(
            model=model_name,
            archetype=archetype,
            target_params=target_params,
            status="skipped",
            note=f"No hyperparameters defined for target {target_params}.",
        )

    # 1. Generate/load the main dataset (for train and validation)
    translated_path = _ensure_translated_dataset(
        model_name=model_name,
        archetype=archetype,
        force_regenerate=force_regenerate,
        seed=seed,
        num_samples=config.data.num_samples,
    )
    # 2. Generate/load the separate unseen test dataset of size 2048
    translated_test_path = _ensure_translated_dataset(
        model_name=model_name,
        archetype=archetype,
        force_regenerate=force_regenerate,
        seed=seed + 2 * 10**9,
        num_samples=config.data.num_test_samples,
    )

    # 3. Always use ArchetypeDataModule with separate test path
    datamodule = ArchetypeDataModule(
        translated_dataset_path=translated_path,
        translated_test_path=translated_test_path,
        batch_size=batch_size,
        seed=seed,
        model_name=model_name,
    )

    hyperparams_dict = dataclasses.asdict(model_config.sweep[target_params])
    cache_dict = {
        "model_name": model_name,
        "archetype": archetype,
        "target_params": target_params,
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "hyperparams": hyperparams_dict,
        "min_epochs": config.training.min_epochs,
        "patience": config.training.early_stopping_patience,
        "lr": config.training.learning_rate,
        "wd": config.training.weight_decay,
        "dropout": getattr(model_config, "dropout", 0.0),
    }

    cache_key = hashlib.sha256(
        json.dumps(cache_dict, sort_keys=True).encode()
    ).hexdigest()
    cache_dir = Path("data/.results_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"eval_{cache_key}.pt"

    if not force_retrain and cache_path.exists():
        try:
            cached_result = torch.load(cache_path, weights_only=False)
            return cached_result
        except Exception:
            pass

    task_type = "classification"
    model = _build_model(model_name, task_type, target_params, archetype)

    logger = CSVLogger(
        save_dir="logs",
        name=f"{model_name}_{archetype}_{target_params}",
        version=f"s{seed}_{datetime.now().strftime('%H%M%S%f')}",
    )

    trainer = pl.Trainer(
        min_epochs=config.training.min_epochs,
        max_epochs=epochs,
        accelerator=accelerator,
        devices="auto",
        logger=logger,
        enable_checkpointing=True,
        enable_progress_bar=not multi_threaded,  # due to multi-threaded mode
        enable_model_summary=not multi_threaded,  # due to multi-threaded mode
        callbacks=_get_trainer_callbacks(
            min_val_metric=min_val_metric, patience=patience
        ),
        gradient_clip_val=1.0,
        reload_dataloaders_every_n_epochs=0,
    )

    trainer.fit(model, datamodule=datamodule)
    test_metrics = trainer.test(
        model, datamodule=datamodule, ckpt_path="best", verbose=False
    )
    metrics = test_metrics[0] if test_metrics else {}

    try:
        metrics_df = pd.read_csv(f"{logger.log_dir}/metrics.csv")
    except (FileNotFoundError, pd.errors.EmptyDataError):
        metrics_df = None

    from lightning.pytorch.utilities.model_summary import ModelSummary

    summary = ModelSummary(model)
    inference_flops = summary.total_flops
    trainable_params = summary.trainable_parameters

    epochs_trained = max(1, trainer.current_epoch)
    num_train_samples = (
        len(datamodule.train_ds) if datamodule.train_ds is not None else 0
    )
    training_flops = (
        inference_flops * 3 * num_train_samples * epochs_trained
        if inference_flops is not None
        else None
    )

    result = EvalResult(
        model=model_name,
        archetype=archetype,
        target_params=target_params,
        status="ok",
        test_loss=float(metrics.get("test_loss")) if "test_loss" in metrics else None,
        test_metric=float(metrics.get("test_metric"))
        if "test_metric" in metrics
        else None,
        model_obj=model,
        metrics_df=metrics_df,
        inference_flops=inference_flops,
        training_flops=training_flops,
        trainable_params=trainable_params,
    )

    torch.save(result, cache_path)
    return result


_RESULTS_DIR = Path("results")
_index_lock = threading.Lock()


def save_run_results(
    result: EvalResult,
    *,
    archetype: str,
    num_samples: int,
    epochs: int,
    batch_size: int,
    seed: int,
    patience: int | None = None,
    extra: dict | None = None,
) -> Path:
    """Persist a single run's results to ``results/<run_id>/``."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{result.model}_{archetype}_n{num_samples}_s{seed}_{ts}"
    run_dir = _RESULTS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    config_dict = {
        "model": result.model,
        "archetype": archetype,
        "num_samples": num_samples,
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "patience": patience,
        "timestamp": ts,
    }
    if extra:
        config_dict.update(extra)
    (run_dir / "config.json").write_text(json.dumps(config_dict, indent=2))

    summary_dict = {
        "status": result.status,
        "test_loss": result.test_loss,
        "test_metric": result.test_metric,
        "note": result.note,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary_dict, indent=2))

    if result.metrics_df is not None:
        result.metrics_df.to_csv(run_dir / "metrics.csv", index=False)

    if result.model_obj is not None:
        torch.save(result.model_obj.state_dict(), run_dir / "model.pt")

    row = {
        "run_id": run_id,
        "model": result.model,
        "archetype": archetype,
        "num_samples": num_samples,
        "epochs": epochs,
        "seed": seed,
        "patience": patience,
        "status": result.status,
        "test_loss": result.test_loss,
        "test_metric": result.test_metric,
        "timestamp": ts,
    }
    index_path = _RESULTS_DIR / "index.csv"
    with _index_lock:
        write_header = not index_path.exists()
        with open(index_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    return run_dir


def _expand_choices(
    model_args: list[str], archetype_arg: str
) -> tuple[list[str], list[str]]:
    if "all" in model_args:
        models = [m for m in MODEL_CHOICES if m != "all"]
    else:
        models = model_args
    archetypes = (
        [a for a in ARCHETYPE_CHOICES if a != "all"]
        if archetype_arg == "all"
        else [archetype_arg]
    )
    return models, archetypes


def _aggregate_results(results: list[EvalResult]) -> list[dict]:
    from collections import defaultdict

    import numpy as np

    grouped = defaultdict(list)
    for r in results:
        grouped[(r.model, r.archetype, r.target_params)].append(r)

    aggregated = []
    for (model, archetype, target_params), runs in grouped.items():
        non_skipped = [r for r in runs if r.status == "ok"]

        if not non_skipped:
            first = runs[0]
            aggregated.append(
                {
                    "model": model,
                    "archetype": archetype,
                    "target_params": target_params,
                    "status": first.status,
                    "note": first.note,
                    "num_seeds": len(runs),
                }
            )
            continue

        losses = [r.test_loss for r in non_skipped if r.test_loss is not None]
        metrics = [r.test_metric for r in non_skipped if r.test_metric is not None]

        loss_mean = np.mean(losses) if losses else None
        loss_std = np.std(losses, ddof=1) if len(losses) > 1 else 0.0
        if loss_std is None or np.isnan(loss_std):
            loss_std = 0.0
        loss_lower = np.min(losses) if losses else None
        loss_upper = np.max(losses) if losses else None

        metric_mean = np.mean(metrics) if metrics else None
        metric_std = np.std(metrics, ddof=1) if len(metrics) > 1 else 0.0
        if metric_std is None or np.isnan(metric_std):
            metric_std = 0.0
        metric_lower = np.min(metrics) if metrics else None
        metric_upper = np.max(metrics) if metrics else None

        inference_flops = non_skipped[0].inference_flops
        training_flops = non_skipped[0].training_flops
        trainable_params = non_skipped[0].trainable_params

        aggregated.append(
            {
                "model": model,
                "archetype": archetype,
                "target_params": target_params,
                "trainable_params": trainable_params,
                "status": "ok",
                "num_seeds": len(non_skipped),
                "test_loss_mean": loss_mean,
                "test_loss_std": loss_std,
                "test_loss_lower": loss_lower,
                "test_loss_upper": loss_upper,
                "test_metric_mean": metric_mean,
                "test_metric_std": metric_std,
                "test_metric_lower": metric_lower,
                "test_metric_upper": metric_upper,
                "inference_flops": inference_flops,
                "training_flops": training_flops,
            }
        )

    return aggregated


def _print_summary(aggregated: list[dict]) -> None:
    print("\n=== Evaluation Summary ===")
    for result in aggregated:
        if result["status"] == "skipped":
            continue
        base = (
            f"model={result['model']:11} "
            f"archetype={result['archetype']:13} "
            f"target_params={result['target_params']:<7} "
            f"num_seeds={result['num_seeds']:<2}"
        )
        if result["status"] == "ok":
            print(
                f"{base} | loss: mean={result['test_loss_mean']:.4f} std={result['test_loss_std']:.4f} range=[{result['test_loss_lower']:.4f}, {result['test_loss_upper']:.4f}] | "
                f"metric: mean={result['test_metric_mean']:.4f} std={result['test_metric_std']:.4f} range=[{result['test_metric_lower']:.4f}, {result['test_metric_upper']:.4f}]"
            )
        else:
            print(f"{base} note={result.get('note')}")


def _format_value(val) -> str:
    if val is None:
        return ""
    try:
        fval = float(val)
    except (ValueError, TypeError):
        return str(val)

    if fval == 0:
        if isinstance(val, int):
            return "0"
        return "0.000"

    import math

    exponent = int(math.floor(math.log10(abs(fval))))

    if abs(exponent) > 2:
        return f"{fval:.3e}"
    else:
        if isinstance(val, int) or (isinstance(val, float) and val.is_integer()):
            return str(int(fval))
        return f"{fval:.3f}"


def _save_results_to_csv(aggregated: list[dict], output_path: str) -> None:
    out_path = Path(output_path)
    if out_path.parent:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    regular_data = []
    for r in aggregated:
        if r["status"] == "skipped":
            continue
        regular_data.append(
            {
                "model": r["model"],
                "archetype": r["archetype"],
                "target_params": _format_value(r["target_params"]),
                "trainable_params": _format_value(r["trainable_params"]),
                "test_loss": _format_value(r["test_loss_mean"]),
                "test_metric": _format_value(r["test_metric_mean"]),
                "inference_flops": _format_value(r["inference_flops"]),
                "training_flops": _format_value(r["training_flops"]),
            }
        )
    df_regular = pd.DataFrame(regular_data)
    csv_regular = df_regular.to_csv(index=False, lineterminator="\n").rstrip("\r\n")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        f.write(csv_regular)
    print(f"\nSaved regular evaluation results to {out_path.resolve()}")

    detailed_path = out_path.with_name(f"{out_path.stem}_detailed{out_path.suffix}")
    detailed_data = []
    for r in aggregated:
        if r["status"] == "skipped":
            continue
        detailed_data.append(
            {
                "model": r["model"],
                "archetype": r["archetype"],
                "target_params": _format_value(r["target_params"]),
                "trainable_params": _format_value(r["trainable_params"]),
                "num_seeds": _format_value(r["num_seeds"]),
                "test_loss_mean": _format_value(r["test_loss_mean"]),
                "test_loss_std": _format_value(r["test_loss_std"]),
                "test_loss_lower": _format_value(r["test_loss_lower"]),
                "test_loss_upper": _format_value(r["test_loss_upper"]),
                "test_metric_mean": _format_value(r["test_metric_mean"]),
                "test_metric_std": _format_value(r["test_metric_std"]),
                "test_metric_lower": _format_value(r["test_metric_lower"]),
                "test_metric_upper": _format_value(r["test_metric_upper"]),
                "inference_flops": _format_value(r["inference_flops"]),
                "training_flops": _format_value(r["training_flops"]),
            }
        )
    df_detailed = pd.DataFrame(detailed_data)
    csv_detailed = df_detailed.to_csv(index=False, lineterminator="\n").rstrip("\r\n")
    with open(detailed_path, "w", newline="", encoding="utf-8") as f:
        f.write(csv_detailed)
    print(f"Saved detailed evaluation results to {detailed_path.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate model(s) on archetype dataset(s).",
    )
    parser.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        nargs="+",
        default=["mlp"],
        help="Choose one or more models (space-separated) or 'all'.",
    )
    parser.add_argument(
        "--archetype",
        choices=ARCHETYPE_CHOICES,
        default="mlp_example",
        help="Choose a single archetype or 'all'.",
    )
    parser.add_argument(
        "--target-params",
        type=int,
        default=None,
        help="Specify a single target parameter count. Defaults to running all sweeps.",
    )

    parser.add_argument("--epochs", type=int, default=config.training.max_epochs)
    parser.add_argument("--batch-size", type=int, default=config.data.batch_size)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=1,
        help="Number of seeds to run the evaluations over.",
    )
    parser.add_argument(
        "--force-regenerate",
        action="store_true",
        help="Regenerate and re-translate archetype data even if files already exist.",
    )
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Ignore cached evaluation results and force retraining.",
    )
    parser.add_argument(
        "--accelerator",
        type=str,
        default="auto",
        choices=["auto", "cpu", "gpu"],
        help="Choose hardware accelerator.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Number of parallel jobs to run.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="evaluation_results.csv",
        help="Path to save the evaluation results CSV file.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=config.data.num_samples,
        help="Joint size of train and val sets.",
    )
    parser.add_argument(
        "--test-size",
        type=int,
        default=config.data.test_size,
        help="Fixed test set size.",
    )

    return parser.parse_args()


def _run_single(model_name, archetype, target_params, seed, args):
    return evaluate_pair(
        model_name=model_name,
        archetype=archetype,
        target_params=target_params,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=seed,
        force_regenerate=args.force_regenerate,
        force_retrain=args.force_retrain,
        accelerator=args.accelerator,
        multi_threaded=args.n_jobs > 1,
    )


def main() -> None:
    args = parse_args()
    config.data.num_samples = args.num_samples
    config.data.test_size = args.test_size
    pl.seed_everything(args.seed, workers=True)

    models, archetypes = _expand_choices(args.model, args.archetype)
    target_params_list = (
        [args.target_params] if args.target_params else config.parameter_targets
    )

    jobs = [
        delayed(_run_single)(model_name, archetype, target_params, seed, args)
        for model_name in models
        for archetype in archetypes
        for target_params in target_params_list
        for seed in range(args.seed, args.seed + args.num_seeds)
    ]

    results = Parallel(n_jobs=args.n_jobs, prefer="processes")(jobs)
    aggregated = _aggregate_results(results)
    _print_summary(aggregated)
    if args.output:
        _save_results_to_csv(aggregated, args.output)


if __name__ == "__main__":
    main()
