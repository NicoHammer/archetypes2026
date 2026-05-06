import argparse
import math
from pathlib import Path
from typing import Any

import torch
import torch_geometric.data.data
from torch_geometric.data import Data


def _coerce_to_graph(item: Any) -> Data:
    if isinstance(item, (list, tuple)):
        x_raw, y_raw = item[0], item[1]
    else:
        raise TypeError("Expected tuple/list.")

    x_1d = torch.as_tensor(x_raw, dtype=torch.float32).flatten()

    # calculate N from the vector
    d = x_1d.shape[0]
    N = int(math.sqrt(d))
    matrix = x_1d.view(N, N)

    # 1. extract node features (diagonal) -> Shape [N, 1]
    x_nodes = torch.diagonal(matrix).unsqueeze(1)

    # 2. extract edges (off-diagonal)
    adj = matrix.clone()
    adj.fill_diagonal_(0)  # remove node features from adjacency evaluation

    # find indices where edges exist (handles both directed and undirected)
    edge_indices = torch.nonzero(adj, as_tuple=False)
    edge_index = edge_indices.t().contiguous()  # Shape [2, num_edges]

    # 3. extract continuous edge weights
    edge_weight = adj[edge_index[0], edge_index[1]]

    y_tensor = torch.tensor([y_raw], dtype=torch.float32)

    return Data(x=x_nodes, edge_index=edge_index, edge_weight=edge_weight, y=y_tensor)


def translate_gcn_dataset(
    source_path: str | Path, target_path: str | Path
) -> list[Data]:
    source = Path(source_path)
    target = Path(target_path)

    data = torch.load(source, weights_only=False)
    translated: list[Data] = []

    for item in data:
        graph_data = _coerce_to_graph(item)
        translated.append(graph_data)

    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(translated, target)
    return translated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Translate an archetype for the GCN.")
    parser.add_argument(
        "--archetype", type=str, default="relational", help="The archetype to translate"
    )
    args = parser.parse_args()

    translate_gcn_dataset(
        source_path=Path("data") / f"{args.archetype}_raw.pt",
        target_path=Path("data") / f"{args.archetype}_to_gcn.pt",
    )
