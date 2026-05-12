import math
from pathlib import Path

import networkx as nx
import torch
from torch.utils.data import Dataset

from config import config
from data_generation.label import Label


class GCNDataset(Dataset):
    """Procedural dataset for a baseline GCN classification task."""

    def __init__(
        self,
        size: int | None = None,
        n: int | None = None,
        noise_std: float = 0.15,
        seed: int = 42,
    ) -> None:
        self.size = size if size is not None else config.data.num_samples
        self.d = n if n is not None else config.data.input_dim
        self.noise_std = noise_std
        self.seed = seed

        # calculate graph size N based on vector dimension d
        self.N = int(math.sqrt(self.d))
        if self.N * self.N != self.d:
            raise ValueError(
                f"Input dimension {self.d} must be a perfect square for the Adjacency-Feature Matrix."
            )

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, Label]:
        generator = torch.Generator().manual_seed(self.seed + idx)

        y = idx % 2
        _nx_seed = self.seed + idx

        if y == 1:
            G = nx.path_graph(self.N)
        else:
            G = nx.disjoint_union(nx.cycle_graph(self.N - 2), nx.path_graph(2))

        mapping = dict(
            zip(G.nodes(), torch.randperm(self.N, generator=generator).tolist())
        )
        G = nx.relabel_nodes(G, mapping)
        matrix = torch.zeros((self.N, self.N))
        for u, v in G.edges():
            matrix[u, v] = matrix[v, u] = 1.0

        degrees = matrix.sum(dim=1)
        node_features = degrees + (
            torch.randn(self.N, generator=generator) * self.noise_std
        )
        matrix += torch.diag(node_features)

        return matrix.flatten(), y, Label.RELATIONAL


def generate_gcn_dataset(
    save_path: str | Path,
    n: int | None = None,
    noise_std: float = 0.15,
    seed: int = 42,
) -> list[tuple[torch.Tensor, int, Label]]:
    """Generate and persist a procedural GCN dataset."""
    dataset = GCNDataset(n=n, noise_std=noise_std, seed=seed)
    samples = [dataset[i] for i in range(dataset.size)]

    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(samples, output_path)
    return samples


if __name__ == "__main__":
    generate_gcn_dataset(
        save_path=Path("data") / "relational_raw.pt",
    )
