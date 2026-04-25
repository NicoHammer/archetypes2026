from pathlib import Path

import torch
from torch.utils.data import Dataset

from config import config
from data_generation.label import Label


class GNNDataset(Dataset):
    """Procedural dataset for a baseline GNN classification task."""

    def __init__(
        self,
        size: int = 1024,
        n: int | None = None,
        noise_std: float = 0.15,
        seed: int = 42,
    ) -> None:
        self.size = size
        self.n = n if n is not None else config.data.input_dim
        self.noise_std = noise_std
        self.seed = seed

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, Label]:
        generator = torch.Generator().manual_seed(self.seed + idx)

        # TODO: Define procedural generation logic.
        # for now, it just generates a 1D vector like the MLP
        x = torch.randn(self.n, generator=generator)

        # dummy signal for testing
        signal = (
            x.sum() + torch.randn(1, generator=generator).squeeze() * self.noise_std
        )
        y = int(signal > 0.0)

        return x, y, Label.RELATIONAL


def generate_gnn_dataset(
    num_samples: int,
    save_path: str | Path,
    n: int | None = None,
    noise_std: float = 0.15,
    seed: int = 42,
) -> list[tuple[torch.Tensor, int, Label]]:
    """Generate and persist a procedural GNN dataset."""
    dataset = GNNDataset(size=num_samples, n=n, noise_std=noise_std, seed=seed)
    samples = [dataset[i] for i in range(num_samples)]

    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(samples, output_path)
    return samples


if __name__ == "__main__":
    generate_gnn_dataset(
        num_samples=1024,
        save_path=Path("data") / "relational_raw.pt",
    )
