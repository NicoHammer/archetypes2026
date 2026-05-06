import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv, global_mean_pool

from models.base import ArchetypeModel


class GNN(ArchetypeModel):
    """Skeleton GNN baseline using PyTorch Geometric."""

    def __init__(
        self,
        node_dim: int,
        hidden_dims: list[int],
        learning_rate: float,
        weight_decay: float,
        dropout: float = 0.1,
        task_type: str = "classification",
    ) -> None:
        super().__init__(
            learning_rate=learning_rate, weight_decay=weight_decay, task_type=task_type
        )
        self.save_hyperparameters()

        # TODO: Define GNN layers (e.g., GCNConv, GATConv, SAGEConv)
        # placeholder: a simple 2-layer GCN
        self.conv1 = GCNConv(node_dim, hidden_dims[0])
        self.conv2 = GCNConv(
            hidden_dims[0], hidden_dims[1] if len(hidden_dims) > 1 else hidden_dims[0]
        )

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dims[-1], 1)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor
    ) -> torch.Tensor:
        # TODO: Implement the forward pass (message passing + pooling)
        x = self.conv1(x, edge_index).relu()
        x = self.dropout(x)
        x = self.conv2(x, edge_index).relu()

        # pool node features into a single graph representation
        x = global_mean_pool(x, batch)
        return self.classifier(x)

    def _shared_step(self, batch, stage: str) -> torch.Tensor:
        x, edge_index, batch_idx, y = batch.x, batch.edge_index, batch.batch, batch.y
        y = y.float().view(-1, 1)

        logits = self(x, edge_index, batch_idx)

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
