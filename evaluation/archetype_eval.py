from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass
from pathlib import Path

import lightning.pytorch as pl
import pandas as pd
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader, Dataset, random_split
from torch_geometric.loader import DataLoader as PyGDataLoader

from config import config
from data_generation.cnn_gen import generate_cnn_dataset
from data_generation.gnn_gen import generate_gnn_dataset
from data_generation.kan_gen import generate_kan_dataset
from data_generation.mlp_example_gen import generate_mlp_example_dataset
from data_generation.transformer_gen import generate_transformer_dataset
from models.cnn import CNN
from models.gnn import GNN
from models.kan import KAN
from models.mlp import MLP
from models.transformer import Transformer
from translation.to_cnn import translate_cnn_dataset
from translation.to_gnn import translate_gnn_dataset
from translation.to_kan import translate_kan_dataset
from translation.to_mlp_example import translate_mlp_example_dataset
from translation.to_transformer import translate_transformer_dataset

warnings.filterwarnings("ignore", message=".*isinstance\\(treespec.*")
warnings.filterwarnings("ignore", message=".*weights_only=False.*")
torch.set_float32_matmul_precision("medium")

MODEL_CHOICES = ["mlp", "cnn", "gnn", "kan", "rnn", "transformer", "all"]

ARCHETYPE_CHOICES = [
    "mlp_example",
    "sequential",
    "spatial",
    "relational",
    "transformer",
    "mathematical",
    "all",
]

SUPPORTED_MODEL_ARCHETYPE = {
    ("cnn", "spatial"),
    ("mlp", "spatial"),
    ("mlp", "mlp_example"),
    ("gnn", "relational"),
    ("kan", "mathematical"),
    ("mlp", "mathematical"),
    ("mlp", "transformer"),
    ("transformer", "mlp_example"),
    ("transformer", "transformer"),
    ("rnn", "sequential"),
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


class ArchetypeDataModule(pl.LightningDataModule):
    """LightningDataModule that handles split and DataLoader creation."""

    def __init__(
        self,
        translated_dataset_path: Path,
        batch_size: int,
        seed: int,
        model_name: str,
    ) -> None:
        super().__init__()
        self.translated_dataset_path = translated_dataset_path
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

        samples = torch.load(self.translated_dataset_path, weights_only=False)

        if self.model_name == "gnn":
            dataset = (
                samples  # PyG translated datasets are already lists of Data objects
            )
        else:
            dataset = TupleDataset(samples)

        dataset_len = len(dataset)
        if dataset_len < 3:
            raise ValueError("Need at least 3 samples to split into train/val/test.")

        generator = torch.Generator().manual_seed(self.seed)

        if config.data.split_strategy == "standard":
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
            return

        if config.data.split_strategy == "cross_validation":
            raise NotImplementedError("K-Fold cross validation logic not yet written.")

        raise ValueError(f"Unknown split strategy: {config.data.split_strategy}")

    def train_dataloader(self) -> DataLoader:
        if self.train_ds is None:
            raise RuntimeError(
                "DataModule.setup must run before requesting dataloaders."
            )

        DataLoaderClass = DataLoader
        if self.model_name == "gnn":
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
        if self.model_name == "gnn":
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
        if self.model_name == "gnn":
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
    status: str
    test_loss: float | None = None
    test_metric: float | None = None
    note: str | None = None
    model_obj: pl.LightningModule | None = None
    metrics_df: pd.DataFrame | None = None


def _get_trainer_callbacks() -> list[pl.Callback]:
    """Create callbacks for early stopping and best-checkpoint tracking."""
    return [
        EarlyStopping(
            monitor="val_loss",
            patience=config.training.early_stopping_patience,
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


def _count_parameters(model: pl.LightningModule) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _build_model(model_name: str, task_type: str) -> pl.LightningModule:
    if model_name == "mlp":
        num_hidden_layers = len(config.mlp.hidden_dims)

        if num_hidden_layers > config.budget.max_layers:
            raise ValueError(
                f"MLP configured with {num_hidden_layers} hidden layers, "
                f"which exceeds the global budget of {config.budget.max_layers}!"
            )

        return MLP(
            input_dim=config.data.input_dim,
            hidden_dims=config.mlp.hidden_dims,
            dropout=config.mlp.dropout,
            learning_rate=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            task_type=task_type,
        )

    if model_name == "transformer":
        if config.transformer.n_layers > config.budget.max_layers:
            raise ValueError(
                f"Transformer configured with {config.transformer.n_layers} layers, "
                f"which exceeds the global budget of {config.budget.max_layers}!"
            )
        return Transformer(
            input_dim=config.data.input_dim,
            n_tokens=config.transformer.n_tokens,
            d_model=config.transformer.d_model,
            n_heads=config.transformer.n_heads,
            n_layers=config.transformer.n_layers,
            dim_feedforward=config.transformer.dim_feedforward,
            dropout=config.transformer.dropout,
            learning_rate=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
        )

    if model_name == "cnn":
        return CNN(
            in_channels=1,
            dropout=config.mlp.dropout,
            learning_rate=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            task_type=task_type,
        )

    if model_name == "gnn":
        num_hidden_layers = len(config.gnn.hidden_dims)

        if num_hidden_layers > config.budget.max_layers:
            raise ValueError(
                f"GNN configured with {num_hidden_layers} hidden layers, "
                f"which exceeds the global budget of {config.budget.max_layers}!"
            )

        return GNN(
            node_dim=config.data.input_dim,
            hidden_dims=config.gnn.hidden_dims,
            dropout=config.gnn.dropout,
            learning_rate=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            task_type=task_type,
        )

    if model_name == "kan":
        return KAN(
            input_dim=config.data.input_dim,
            hidden_dims=config.kan.hidden_dims,
            learning_rate=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            grid_size=config.kan.grid_size,
            spline_order=config.kan.spline_order,
            task_type=task_type,
        )
    if model_name == "rnn":
        from models.rnn import RNN
        return RNN(
            input_dim=config.data.input_dim,
            hidden_dim=config.rnn.hidden_dim,
            num_layers=config.rnn.num_layers,
            dropout=config.rnn.dropout,
            learning_rate=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            task_type=task_type,
        )

    raise NotImplementedError(f"Model '{model_name}' is not implemented yet.")


def _ensure_translated_dataset(
    model_name: str,
    archetype: str,
    num_samples: int,
    force_regenerate: bool,
) -> Path:
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generation (driven by archetype)
    if archetype == "mlp_example":
        raw_path = data_dir / "mlp_example_raw.pt"
        if force_regenerate or not raw_path.exists():
            generate_mlp_example_dataset(
                num_samples=num_samples, save_path=raw_path, n=config.data.input_dim
            )
    elif archetype == "relational":
        raw_path = data_dir / "relational_raw.pt"
        if force_regenerate or not raw_path.exists():
            generate_gnn_dataset(
                num_samples=num_samples, save_path=raw_path, n=config.data.input_dim
            )
    elif archetype == "spatial":
        raw_path = data_dir / "spatial_raw.pt"
        if force_regenerate or not raw_path.exists():
            generate_cnn_dataset(
                num_samples=num_samples, save_path=raw_path, n=config.data.input_dim
            )
    # TODO: Runan - support for multi dim KAN
    elif archetype == "mathematical":
        raw_path = data_dir / "kan_raw.pt"
        generate_kan_dataset(
            num_samples=num_samples,
            save_path=raw_path,
            x_dim=config.kan.x_dim,
            y_dim=config.kan.y_dim,
            result_dim=config.kan.result_dim,
        )
    elif archetype == "transformer":
        raw_path = data_dir / "transformer_raw.pt"
        if force_regenerate or not raw_path.exists():
            generate_transformer_dataset(
                num_samples=num_samples, save_path=raw_path, n=config.data.input_dim
            )
    elif archetype == "sequential":
        raw_path = data_dir / "rnn_raw.pt"
        if force_regenerate or not raw_path.exists():
            from data_generation.rnn_gen import generate_rnn_dataset
            generate_rnn_dataset(num_samples=num_samples, save_path=raw_path)
    else:
        raise NotImplementedError(
            f"Generation for archetype '{archetype}' is not implemented yet."
        )

    # 2. Translation (driven by model and archetype)
    translated_path = data_dir / f"{archetype}_to_{model_name}.pt"

    if force_regenerate or not translated_path.exists():
        if model_name == "mlp":
            translate_mlp_example_dataset(
                source_path=raw_path, target_path=translated_path
            )
        elif model_name == "gnn":
            translate_gnn_dataset(source_path=raw_path, target_path=translated_path)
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

    return translated_path


def evaluate_pair(
    model_name: str,
    archetype: str,
    epochs: int,
    batch_size: int,
    num_samples: int,
    seed: int,
    force_regenerate: bool,
    accelerator: str = "auto",
) -> EvalResult:
    # Ensure exact same initialization whether run alone or inside a batch
    pl.seed_everything(seed, workers=True)

    if (model_name, archetype) not in SUPPORTED_MODEL_ARCHETYPE:
        return EvalResult(
            model=model_name,
            archetype=archetype,
            status="skipped",
            note="Skeleton placeholder: model/archetype support not implemented yet.",
        )

    translated_path = _ensure_translated_dataset(
        model_name=model_name,
        archetype=archetype,
        num_samples=num_samples,
        force_regenerate=force_regenerate,
    )
    datamodule = ArchetypeDataModule(
        translated_dataset_path=translated_path,
        batch_size=batch_size,
        seed=seed,
        model_name=model_name,
    )

    task_type = "regression" if archetype == "mathematical" else "classification"
    model = _build_model(model_name, task_type)

    param_count = _count_parameters(model)
    if param_count > config.budget.max_parameters:
        raise ValueError(
            f"Model {model_name} has {param_count} parameters, "
            f"which exceeds the global budget of {config.budget.max_parameters}!"
        )

    logger = CSVLogger(save_dir="logs", name=f"{model_name}_{archetype}")

    trainer = pl.Trainer(
        max_epochs=epochs,
        accelerator=accelerator,
        devices="auto",
        logger=logger,
        enable_checkpointing=True,
        enable_progress_bar=True,
        callbacks=_get_trainer_callbacks(),
        gradient_clip_val=1.0,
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

    return EvalResult(
        model=model_name,
        archetype=archetype,
        status="ok",
        test_loss=float(metrics.get("test_loss")) if "test_loss" in metrics else None,
        test_metric=float(metrics.get("test_metric"))
        if "test_metric" in metrics
        else None,
        model_obj=model,
        metrics_df=metrics_df,
    )


def _expand_choices(model_arg: str, archetype_arg: str) -> tuple[list[str], list[str]]:
    models = (
        [m for m in MODEL_CHOICES if m != "all"] if model_arg == "all" else [model_arg]
    )
    archetypes = (
        [a for a in ARCHETYPE_CHOICES if a != "all"]
        if archetype_arg == "all"
        else [archetype_arg]
    )
    return models, archetypes


def _print_summary(results: list[EvalResult]) -> None:
    print("\n=== Evaluation Summary ===")
    for result in results:
        base = f"model={result.model:11} archetype={result.archetype:13} status={result.status:7}"
        if result.status == "ok":
            print(
                f"{base} test_loss={result.test_loss:.4f} test_metric={result.test_metric:.4f}"
            )
        else:
            print(f"{base} note={result.note}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate model(s) on archetype dataset(s).",
    )
    parser.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        default="mlp",
        help="Choose a single model or 'all'.",
    )
    parser.add_argument(
        "--archetype",
        choices=ARCHETYPE_CHOICES,
        default="mlp_example",
        help="Choose a single archetype or 'all'.",
    )

    parser.add_argument("--epochs", type=int, default=config.training.max_epochs)
    parser.add_argument("--batch-size", type=int, default=config.data.batch_size)
    parser.add_argument("--num-samples", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--force-regenerate",
        action="store_true",
        help="Regenerate and re-translate archetype data even if files already exist.",
    )
    parser.add_argument(
        "--accelerator",
        type=str,
        default="auto",
        choices=["auto", "cpu", "gpu"],
        help="Choose hardware accelerator.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    models, archetypes = _expand_choices(args.model, args.archetype)

    results: list[EvalResult] = []
    for model_name in models:
        for archetype in archetypes:
            result = evaluate_pair(
                model_name=model_name,
                archetype=archetype,
                epochs=args.epochs,
                batch_size=args.batch_size,
                num_samples=args.num_samples,
                seed=args.seed,
                force_regenerate=args.force_regenerate,
                accelerator=args.accelerator,
            )
            results.append(result)

    _print_summary(results)


if __name__ == "__main__":
    main()
