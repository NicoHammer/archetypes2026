import torch
from torch import nn

from models.base import ArchetypeModel


class CNN(ArchetypeModel):
    def __init__(
        self,
        learning_rate: float,
        weight_decay: float,
        dropout: float = 0.1,
        in_channels: int = 1,
    ) -> None:
        super().__init__(learning_rate=learning_rate, weight_decay=weight_decay)
        self.save_hyperparameters()

        # Input is 8x8.
        # Just an example CNN
        # TODO: properly architect a CNN for a 8x8 classification task
        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels, 12, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(12, 24, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.gap = nn.AdaptiveAvgPool2d(1)

        # Just a fully-connected layer
        self.classifier = nn.Sequential(
            nn.Linear(24, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x.float())
        x = self.gap(x)

        x = x.flatten(1)

        return self.classifier(x)
