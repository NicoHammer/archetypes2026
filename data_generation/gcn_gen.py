import math
from pathlib import Path

import torch
from torch.utils.data import Dataset

from config import config
from data_generation.label import Label


class GCNDataset(Dataset):
    """Procedural dataset for a baseline GCN classification task."""

    def __init__(
        self,
        size: int = 1024,
        n: int | None = None,
        noise_std: float = 0.15,
        seed: int = 42,
    ) -> None:
        self.size = size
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

        matrix = torch.zeros((self.N, self.N))

        # embed node features on the diagonal with requested noise
        
        # use constant 1s to allow gradients to flow based purely on topology
        node_features = torch.ones(self.N) + torch.randn(self.N, generator=generator) * self.noise_std
        matrix += torch.diag(node_features)

        # enforce perfect 50/50 class balance deterministically
        y = idx % 2
        nodes = torch.randperm(self.N, generator=generator)

        if y == 1:
            # positive class: inject a 3-clique (triangle)
            for i in range(3):
                u, v = nodes[i], nodes[(i + 1) % 3]
                weight = 1.0  # placeholder: can be random continuous weight
                matrix[u, v] = weight
                matrix[v, u] = weight  # symmetric for undirected
        else:
            # negative class: inject a star graph (center node connected to all others)
            # a star graph provably contains 0 triangles.
            center = nodes[0]
            for i in range(1, self.N):
                leaf = nodes[i]
                weight = 1.0  # placeholder: can be random continuous weight
                matrix[center, leaf] = weight
                matrix[leaf, center] = weight

        x_1d = matrix.flatten()

        return x_1d, y, Label.RELATIONAL


def generate_gcn_dataset(
    num_samples: int,
    save_path: str | Path,
    n: int | None = None,
    noise_std: float = 0.15,
    seed: int = 42,
) -> list[tuple[torch.Tensor, int, Label]]:
    """Generate and persist a procedural GCN dataset."""
    dataset = GCNDataset(size=num_samples, n=n, noise_std=noise_std, seed=seed)
    samples = [dataset[i] for i in range(num_samples)]

    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(samples, output_path)
    return samples


if __name__ == "__main__":
    generate_gcn_dataset(
        num_samples=1024,
        save_path=Path("data") / "relational_raw.pt",
    )
