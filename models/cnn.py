import torch
from torch import nn

from models.base import ArchetypeModel


class SimpleCNN(ArchetypeModel):
    def __init__(
        self,
        learning_rate: float,
        weight_decay: float,
        hidden_dims: tuple[int, ...],
        dropout: float = 0.25,
        in_channels: int = 1,
        num_classes: int = 1,
        task_type: str = "classification",
        pool_mode: str = "gap",  # flatten for smiley pattern
    ):
        super().__init__(learning_rate=learning_rate, weight_decay=weight_decay)
        self.save_hyperparameters()

        self.features = nn.Sequential()
        in_ch = in_channels
        for out_ch in hidden_dims:
            self.features.append(self._make_conv_block(in_ch, out_ch))
            in_ch = out_ch

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        classifier_in = hidden_dims[-1]

        hidden_cls = max(classifier_in // 2, 8)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(classifier_in, hidden_cls),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_cls, num_classes),
        )

    def _make_conv_block(self, in_ch, out_ch, stride=1):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=2),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
        )

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=20, min_lr=1e-5
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val_metric"},
        }

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x


# complex CNN, optimised for 16x16 hub-detection
# More aggresive pooling with filters out the spatial archetype 3 length lines
class CNN(ArchetypeModel):
    def __init__(
        self,
        learning_rate: float,
        weight_decay: float,
        hidden_dims: tuple[int, ...] = (16, 32, 64),
        dropout: float = 0.25,
        in_channels: int = 1,
        num_classes: int = 1,
        task_type: str = "classification",
        kernel_size: int | tuple[int, int] = 3,
    ):
        super().__init__(learning_rate=learning_rate, weight_decay=weight_decay)
        self.save_hyperparameters()

        in_ch = in_channels
        self.features = nn.Sequential()

        for i, out_ch in enumerate(hidden_dims):
            # Don't pool for last layer, since that usees adaptative pool
            pool = i < len(hidden_dims) - 1

            self.features.append(
                self._make_conv_block(
                    in_ch, out_ch, kernel_size, pool=pool, dropout=dropout
                )
            )

            in_ch = out_ch

        # Calculates a single average value per channel
        # Simplyfing the data for the classification head
        # Reduces parameter usage/complexity
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # // is divide and round
        hidden_cls = max(hidden_dims[-1] // 2, num_classes)

        # Two fully connected layers for classification
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_dims[-1], hidden_cls),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_cls, num_classes),
        )

    def _make_conv_block(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int | tuple[int, int],
        pool: bool = False,
        dropout: float = 0.25,
    ):
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=1, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.Dropout2d(p=dropout),
        ]

        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2))

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x
