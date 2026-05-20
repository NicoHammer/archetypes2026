import lightning.pytorch as pl
import torch
import torch.nn.functional as F
from torchmetrics.classification import BinaryAccuracy
from torchmetrics.regression import MeanSquaredError


class ArchetypeModel(pl.LightningModule):
    """
    Base LightningModule for all archetype models.
    Handles metrics, shared training steps, loss calculations, and optimizers.
    """

    def __init__(
        self,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-2,
        task_type: str = "classification",
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.task_type = task_type

        # dynamically set metrics based on task type
        if self.task_type == "classification":
            self.train_metric = BinaryAccuracy()
            self.val_metric = BinaryAccuracy()
            self.test_metric = BinaryAccuracy()
        else:
            self.train_metric = MeanSquaredError()
            self.val_metric = MeanSquaredError()
            self.test_metric = MeanSquaredError()

    def _shared_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], stage: str
    ) -> torch.Tensor:
        x, y = batch
        y = y.float().view(-1, 1)

        # calls the forward() method defined in the child classes
        logits = self(x)

        # dynamically calculate loss and predictions
        if self.task_type == "classification":
            loss = F.binary_cross_entropy_with_logits(logits, y)
            preds = torch.sigmoid(logits)
        else:
            loss = F.mse_loss(logits, y)
            preds = logits  # no activation needed for regression

        metric_fn = getattr(self, f"{stage}_metric")
        metric_val = metric_fn(preds, y)

        self.log(
            f"{stage}_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=stage != "train",
            batch_size=y.size(0),
        )
        # log generic "metric" instead of "acc"
        self.log(
            f"{stage}_metric",
            metric_val,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=y.size(0),
        )

        return loss

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        return self._shared_step(batch, stage="train")

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        return self._shared_step(batch, stage="val")

    def test_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        return self._shared_step(batch, stage="test")

    def predict_step(
        self,
        batch: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | list[torch.Tensor],
        batch_idx: int,
    ) -> torch.Tensor:
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        logits = self(x)
        return (logits > 0).long()

    def configure_optimizers(self) -> torch.optim.Optimizer:
        # globally standardized optimizer
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
