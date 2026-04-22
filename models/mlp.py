from collections.abc import Sequence

import lightning.pytorch as pl
import torch
import torch.nn.functional as F
from torch import nn
from torchmetrics.classification import BinaryAccuracy

class MLP(pl.LightningModule):
    """Baseline MLP for binary archetype classification on 1D vectors."""

    def __init__(
        self,
        input_dim: int = 64,
        hidden_dims: Sequence[int] = (128, 64),
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.train_acc = BinaryAccuracy()
        self.val_acc = BinaryAccuracy()
        self.test_acc = BinaryAccuracy()

        layers: list[nn.Module] = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            prev_dim = hidden_dim

        self.backbone = nn.Sequential(*layers)
        
        self.classifier = nn.Linear(prev_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.ndim > 2:
            x = x.flatten(start_dim=1)

        features = self.backbone(x.float())
        return self.classifier(features)

    def _shared_step(self, batch: tuple[torch.Tensor, torch.Tensor], stage: str) -> torch.Tensor:
        x, y = batch
        
        y = y.float().view(-1, 1)
        logits = self(x)
        
        loss = F.binary_cross_entropy_with_logits(logits, y)
        preds = torch.sigmoid(logits)

        acc_metric = getattr(self, f"{stage}_acc")
        acc_metric(preds, y)

        self.log(
            f"{stage}_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=stage != "train",
            batch_size=y.size(0),
        )
        self.log(
            f"{stage}_acc",
            acc_metric,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=y.size(0),
        )
        return loss

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, stage="train")

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, stage="val")

    def test_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, stage="test")

    def predict_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        x, _ = batch
        logits = self(x)
        # for prediction, > 0 means positive class when using BCEWithLogits
        return (logits > 0).long()

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )