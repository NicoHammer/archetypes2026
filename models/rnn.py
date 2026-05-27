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
        archetype: str,
        dropout: float = 0.1,
        task_type: str = "classification",
    ) -> None:
        super().__init__(
            learning_rate=learning_rate, weight_decay=weight_decay, task_type=task_type
        )
        self.save_hyperparameters()

        if archetype == "sequential":
            self.input_size = 2
        elif archetype in ("spatial", "relational"):
            self.input_size = int(input_dim**0.5)
        elif archetype == "transformer":
            self.input_size = 3
        elif archetype == "mlp_example":
            self.input_size = 1
        else:
            raise ValueError(f"Unsupported archetype for RNN: {archetype}")

        self.seq_len = input_dim // self.input_size

        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.classifier(out[:, -1, :])