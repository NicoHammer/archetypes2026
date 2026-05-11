import torch
import torch.nn as nn
from models.base import ArchetypeModel


class RNN(ArchetypeModel):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        learning_rate: float,
        weight_decay: float,
        dropout: float = 0.1,
        task_type: str = "classification",
    ) -> None:
        super().__init__(
            learning_rate=learning_rate, weight_decay=weight_decay, task_type=task_type
        )
        self.save_hyperparameters()

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        x = x.unsqueeze(-1).float()  # (batch, 64) -> (batch, 64, 1)
        out, _ = self.lstm(x)
        return self.classifier(out[:, -1, :])