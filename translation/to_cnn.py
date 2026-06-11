import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import networkx as nx
import numpy as np
import torch

from data_generation.label import Label

type RawSample = dict[str, Any] | Sequence[Any]
type CNNSample = tuple[torch.Tensor, int]
type SequentialMode = Literal["wang", "hatami", "snake"]
type GraphMode = Literal["kamada", "adjacency", "spectral"]


def graph_grid_layout(
    adj_matrix: torch.Tensor,
    features: torch.Tensor,
    grid_size: int = 16,
    return_debug: bool = False,
    graphMode: GraphMode = "spectral",
):
    """
    Simplified version of Lyu, 2019
    Using Kamada-Kawai layout directly, normalizing for collissions
    or spectral, just built-in networkx
    """

    N = features.shape[0]
    half = (grid_size - 1) / 2.0
    margin = 0.5  # some border to prevent off-grid items

    G = nx.from_numpy_array(adj_matrix.numpy())

    # Continuous layout, already scaled and centered to fill the grid.
    pos = None

    if graphMode == "spectral":
        pos = nx.spectral_layout(G, scale=half - margin, center=[half, half])
    elif graphMode == "kamada":
        pos = nx.kamada_kawai_layout(G, scale=half - margin, center=[half, half])
    else:
        raise ValueError(f"Unknown graph mode: {graphMode}")

    pos_cont = torch.from_numpy(np.array([pos[i] for i in range(N)], dtype=np.float32))

    # Round to grid cells and clamp within grid
    pos_int = torch.round(pos_cont).clamp(0, grid_size - 1)

    img = torch.zeros((grid_size, grid_size), dtype=torch.float32)

    # If duplicates, normalize by the number of duplicates to avoid large values skewing the color values
    dups = torch.zeros((grid_size, grid_size), dtype=torch.float32)

    # Place all features on the graph
    for n in range(N):
        cx, cy = int(pos_int[n, 0].item()), int(pos_int[n, 1].item())
        img[cy, cx] += (
            features[n].item() + 10.0
        )  # add margin to avoid zero values, which will be equal to the bg
        dups[cy, cx] += 1.0

    img = img / dups.clamp(min=1.0)

    if return_debug:
        return img, {
            "pos_continiuous": pos_cont,
            "pos_int": pos_int,
            "graph": G,
            "features": features,
        }
    return img


def sequential_to_image(x_tensor: torch.Tensor) -> torch.Tensor:
    seq_len = x_tensor.numel() // 2
    return x_tensor.view(seq_len, 2).t().unsqueeze(1)  # (2, 1, seq_len)


def transformer_to_image(x_tensor: torch.Tensor) -> torch.Tensor:
    """
    Converts 16 token of each 4 features to one row per token, each column being a feature
    """
    features_per_token = 4
    n_tokens = x_tensor.numel() // features_per_token
    return x_tensor.view(1, n_tokens, features_per_token)


def _coerce_to_image_and_label(item: RawSample, graphMode: GraphMode) -> CNNSample:
    """Extract (x, y) from a raw sample and convert x into an image for the CNN (channels, height, width)."""
    if isinstance(item, dict):
        x, y, label = item.get("x"), item.get("y"), item.get("label")
    elif isinstance(item, (list, tuple)):
        if len(item) < 2:
            raise ValueError(
                f"Each sample must contain at least (x, y). Got length {len(item)}"
            )
        x, y, label = item[0], item[1], item[2]
    else:
        raise TypeError(f"Expected dict or Sequence, got {type(item)}")

    if x is None or y is None:
        raise ValueError("Sample is missing 'x' or 'y' data.")

    x_tensor = torch.as_tensor(x, dtype=torch.float32)
    d = x_tensor.numel()
    N = int(d**0.5)

    if label == Label.RELATIONAL and graphMode in ("kamada", "spectral"):
        image = x_tensor.view(N, N)
        features = torch.diag(image)
        adj_matrix = image - torch.diag(features)
        img = graph_grid_layout(adj_matrix, features, grid_size=N*2, graphMode=graphMode)
        return img.unsqueeze(0), int(y)

    if label == Label.RELATIONAL and graphMode == "adjacency":
        return x_tensor.view(1, N, N), int(y)

    if label == Label.SPATIAL:
        return x_tensor.view(1, N, N), int(y)

    if label == Label.SEQUENTIAL:
        return sequential_to_image(x_tensor), int(y)

    if label == Label.TRANSFORMER:
        return transformer_to_image(x_tensor), int(y)

    return x_tensor.view(1, N, N), int(y)


def translate_cnn_dataset(
    source_path: str | Path,
    target_path: str | Path,
    graphMode: GraphMode = "spectral",
) -> list[CNNSample]:
    """Translate a dataset into the CNN expected format tuple of (1 x 8 x 8 image, binary label)."""
    source = Path(source_path)
    target = Path(target_path)

    loaded_data: Any = torch.load(source, weights_only=False)
    if not isinstance(loaded_data, Sequence):
        raise TypeError(f"Loaded data must be a sequence, got {type(loaded_data)}")

    translated: list[CNNSample] = []
    for item in loaded_data:
        x, y = _coerce_to_image_and_label(item, graphMode)
        translated.append((x, 1 if y > 0 else 0))

    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(translated, target)
    return translated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Translate an archetype for the CNN.")
    parser.add_argument(
        "--archetype", type=str, default="spatial", help="The archetype to translate"
    )
    args = parser.parse_args()

    translate_cnn_dataset(
        source_path=Path("data") / f"{args.archetype}_raw.pt",
        target_path=Path("data") / f"{args.archetype}_to_cnn.pt",
    )
