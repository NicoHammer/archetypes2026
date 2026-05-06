from collections.abc import Sequence
import torch
from torch import nn
from models.base import ArchetypeModel
# For the ver.1 of the infrastructure, I assume efficient-kan package is correctly implemented
# package is available at https://github.com/Blealtan/efficient-kan
from efficient_kan import KANLinear

class KAN(ArchetypeModel):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        learning_rate: float,
        weight_decay: float,
        grid_size: int,
        spline_order: int
    ) -> None:
        super().__init__(learning_rate=learning_rate, weight_decay=weight_decay)
        self.save_hyperparameters()

        layers: list[nn.Module] = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                KANLinear(
                    prev_dim, 
                    h_dim, 
                    grid_size=grid_size, 
                    spline_order=spline_order
                    ),
            ])
            prev_dim = h_dim

        self.backbone = nn.Sequential(*layers)
        self.classifier = KANLinear(
            prev_dim, 
            1,
            grid_size=grid_size,
            spline_order=spline_order
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.ndim > 2:
            x = x.flatten(start_dim=1)
        features = self.backbone(x.float())
        return self.classifier(features)
