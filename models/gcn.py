import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv, global_add_pool

from models.base import ArchetypeModel


class GCN(ArchetypeModel):
    """Dynamic GCN baseline supporting continuous edge weights."""

    def __init__(
        self,
        node_dim: int,
        hidden_dims: list[int] | tuple[int, ...],
        learning_rate: float,
        weight_decay: float,
        dropout: float = 0.1,
        task_type: str = "classification",
    ) -> None:
        super().__init__(
            learning_rate=learning_rate, weight_decay=weight_decay, task_type=task_type
        )
        self.save_hyperparameters()

        # dynamic layer construction based on hidden_dims tuple from config
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        if len(hidden_dims) == 0:
            raise ValueError("hidden_dims must contain at least one dimension.")

        # input layer
        self.layers.append(GCNConv(node_dim, hidden_dims[0], normalize=False))
        self.norms.append(nn.LayerNorm(hidden_dims[0]))

        # hidden layers
        for i in range(1, len(hidden_dims)):
            self.layers.append(
                GCNConv(hidden_dims[i - 1], hidden_dims[i], normalize=False)
            )
            self.norms.append(nn.LayerNorm(hidden_dims[i]))

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dims[-1], 1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:

        # message passing with continuous edge weights
        for layer, norm in zip(self.layers, self.norms):
            x = layer(x, edge_index, edge_weight=edge_weight)
            x = norm(x)
            x = F.relu(x)
            x = self.dropout(x)

        # pool node features into a single graph representation
        x = global_add_pool(x, batch)
        return self.classifier(x)

    def _shared_step(self, batch, stage: str) -> torch.Tensor:
        x = batch.x
        edge_index = batch.edge_index
        batch_idx = batch.batch
        y = batch.y.float().view(-1, 1)

        # safely extract edge_weight
        edge_weight = getattr(batch, "edge_weight", None)

        logits = self(x, edge_index, edge_weight, batch_idx)

        if self.task_type == "classification":
            loss = F.binary_cross_entropy_with_logits(logits, y)
            preds = torch.sigmoid(logits)
        else:
            loss = F.mse_loss(logits, y)
            preds = logits

        metric_fn = getattr(self, f"{stage}_metric")
        metric_val = metric_fn(preds, y)

        batch_size = y.size(0)
        self.log(
            f"{stage}_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=stage != "train",
            batch_size=batch_size,
        )
        self.log(
            f"{stage}_metric",
            metric_val,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )

        return loss
