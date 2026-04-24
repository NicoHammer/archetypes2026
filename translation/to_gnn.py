import argparse
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Data


def _coerce_to_graph(item: Any) -> Data:
    # TODO: Implement parsing logic from the raw 1D tuple to a PyG Graph object
    if isinstance(item, (list, tuple)):
        x_raw, y_raw = item[0], item[1]
    else:
        raise TypeError("Expected tuple/list.")

    x_tensor = torch.as_tensor(x_raw, dtype=torch.float32).flatten()

    # TODO: Define how the 1D vector becomes nodes and edges.
    # placeholder: Treat the vector as a single node with no edges.
    x_nodes = x_tensor.unsqueeze(0)  # Shape: (1, N)
    edge_index = torch.empty((2, 0), dtype=torch.long)  # no edges
    y_tensor = torch.tensor([1 if y_raw > 0 else 0], dtype=torch.float32)

    return Data(x=x_nodes, edge_index=edge_index, y=y_tensor)


def translate_gnn_dataset(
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
    parser = argparse.ArgumentParser(description="Translate an archetype for the GNN.")
    parser.add_argument(
        "--archetype", type=str, default="relational", help="The archetype to translate"
    )
    args = parser.parse_args()

    translate_gnn_dataset(
        source_path=Path("data") / f"{args.archetype}_raw.pt",
        target_path=Path("data") / f"{args.archetype}_to_gnn.pt",
    )
