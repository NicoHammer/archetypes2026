import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, GraphConv, global_add_pool

from torch_geometric.utils import add_self_loops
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
        conv_method: str = "GCNConv",
        task_type: str = "classification",
    ) -> None:
        super().__init__(
            learning_rate=learning_rate, weight_decay=weight_decay, task_type=task_type
        )
        self.save_hyperparameters()
        self.conv_method = conv_method

        # dynamic layer construction based on hidden_dims tuple from config
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        if len(hidden_dims) == 0:
            raise ValueError("hidden_dims must contain at least one dimension.")

        conv_dict = {
            "GCNConv": GCNConv,
            "GATConv": GATConv,
            "SAGEConv": SAGEConv,
            "GraphConv": GraphConv,
        }
        if self.conv_method not in conv_dict:
            raise ValueError(f"Unsupported conv_method: {self.conv_method}")
            
        ConvLayer = conv_dict[self.conv_method]

        # input layer
        kwargs = {"normalize": False} if self.conv_method == "GCNConv" else {}
        self.layers.append(ConvLayer(node_dim, hidden_dims[0], **kwargs))
        self.norms.append(nn.LayerNorm(hidden_dims[0]))

        # hidden layers
        for i in range(1, len(hidden_dims)):
            self.layers.append(
                ConvLayer(hidden_dims[i - 1], hidden_dims[i], **kwargs)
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

        # GCNConv drops self-loops when normalize=False, so we must add them manually
        if self.conv_method == "GCNConv":
            edge_index, edge_weight = add_self_loops(
                edge_index, edge_weight, fill_value=1.0, num_nodes=x.size(0)
            )

        # message passing with continuous edge weights
        for layer, norm in zip(self.layers, self.norms):
            if self.conv_method in ["GCNConv", "GraphConv"]:
                x = layer(x, edge_index, edge_weight=edge_weight)
            elif self.conv_method == "GATConv":
                x = layer(x, edge_index, edge_attr=edge_weight)
            else:
                x = layer(x, edge_index)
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
