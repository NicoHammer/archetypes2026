import argparse
import math
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Data

from data_generation.label import Label
from config import config


def _coerce_to_graph(item: Any) -> Data:
    if isinstance(item, (list, tuple)) and len(item) == 3:
        x_raw, y_raw, datatype = item
    else:
        raise TypeError("Expected tuple/list of length 3: (vector, label, datatype).")

    x_1d = torch.as_tensor(x_raw, dtype=torch.float32).flatten()
    y_tensor = torch.tensor([y_raw], dtype=torch.float32)

    if datatype == Label.DEFAULT or datatype == Label.MATHEMATICAL: # TODO: consider if we want to treat mathematical as a special case with a different graph structure
        # nodes: every element in the 64-d vector becomes an isolated node with 1 feature
        # shape becomes [64, 1]
        x_nodes = x_1d.unsqueeze(1)

        # edges: explicitly empty graph
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_weight = torch.empty((0,), dtype=torch.float32)

    elif datatype == Label.RELATIONAL:
        # calculate N from the vector
        d = x_1d.shape[0]
        N = int(math.sqrt(d))
        matrix = x_1d.view(N, N)

        # extract node features (diagonal) -> Shape [N, 1]
        x_nodes = torch.diagonal(matrix).unsqueeze(1)

        # extract edges (off-diagonal)
        adj = matrix.clone()
        adj.fill_diagonal_(0)  # remove node features from adjacency evaluation

        # find indices where edges exist (handles both directed and undirected)
        edge_indices = torch.nonzero(adj, as_tuple=False)
        edge_index = edge_indices.t().contiguous()  # Shape [2, num_edges]

        # extract continuous edge weights
        edge_weight = adj[edge_index[0], edge_index[1]]
        
    elif datatype == Label.TRANSFORMER:
        # calculate dynamic shapes from config
        num_nodes = config.transformer.n_tokens
        features_per_node = config.data.input_dim // num_nodes
        
        # nodes: reshape dynamically
        x_nodes = x_1d.view(num_nodes, features_per_node)
        
        # edges: complete graph over the dynamic number of nodes
        adj = torch.ones((num_nodes, num_nodes), dtype=torch.float32)
        adj.fill_diagonal_(0)  # let GCNConv add the self-loops during forward pass
        
        edge_indices = torch.nonzero(adj, as_tuple=False)
        edge_index = edge_indices.t().contiguous() 
        edge_weight = adj[edge_index[0], edge_index[1]] # all ones
        
    elif datatype == Label.SEQUENTIAL:
        # nodes: each element in the sequence is a node with 1 feature
        x_nodes = x_1d.unsqueeze(1)
        num_nodes = x_nodes.shape[0]

        # edges: Sequential Path Graph (node i connects to node i+1)
        if num_nodes > 1:
            src = torch.arange(0, num_nodes - 1, dtype=torch.long)
            dst = torch.arange(1, num_nodes, dtype=torch.long)
            
            edge_index = torch.stack([src, dst], dim=0)
            edge_weight = torch.ones(num_nodes - 1, dtype=torch.float32)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_weight = torch.empty((0,), dtype=torch.float32)
            
    elif datatype == Label.SPATIAL:
        # nodes: each element in the d-dimensional vector is a pixel (node) with 1 feature
        x_nodes = x_1d.unsqueeze(1)
        d = x_1d.shape[0]
        N = int(math.sqrt(d))  # e.g., 8 for d=64
        
        indices = torch.arange(d).view(N, N)
        
        # horizontal edges (left-to-right)
        h_src = indices[:, :-1].reshape(-1)
        h_dst = indices[:, 1:].reshape(-1)
        
        # vertical edges (top-to-bottom)
        v_src = indices[:-1, :].reshape(-1)
        v_dst = indices[1:, :].reshape(-1)
        
        # combine all edges for an undirected 4-connected grid graph
        # src -> dst and dst -> src for each connection
        src = torch.cat([h_src, h_dst, v_src, v_dst])
        dst = torch.cat([h_dst, h_src, v_dst, v_src])
        
        edge_index = torch.stack([src, dst], dim=0)
        
        # edge weights are set to 1.0 to represent a standard spatial grid
        edge_weight = torch.ones(edge_index.shape[1], dtype=torch.float32)

    else:
        raise NotImplementedError(
            f"Translation for {datatype.name} not yet implemented."
        )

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
