from pathlib import Path

import torch
from torch.utils.data import Dataset

from data_generation.label import Label
from config import config


from pathlib import Path

import torch
from torch.utils.data import Dataset

from data_generation.label import Label
from config import config


class MLPExampleDataset(Dataset):
    """Procedural dataset for a simple MLP baseline classification task."""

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
        x = torch.randn(self.n, generator=generator)

        midpoint = self.n // 2
        signal = x[:midpoint].sum() - x[midpoint:].sum()
        signal = signal + torch.randn(1, generator=generator).squeeze() * self.noise_std
        y = int(signal > 0.0)

        return x, y, Label.DEFAULT


def generate_mlp_example_dataset(
    num_samples: int,
    save_path: str | Path,
    n: int | None = None,
    noise_std: float = 0.15,
    seed: int = 42,
) -> list[tuple[torch.Tensor, int, Label]]:
    """Generate and persist a procedural MLP example dataset."""
    dataset = MLPExampleDataset(size=num_samples, n=n, noise_std=noise_std, seed=seed)
    samples = [dataset[i] for i in range(num_samples)]

    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(samples, output_path)
    return samples


if __name__ == "__main__":
    generate_mlp_example_dataset(
        num_samples=1024,
        save_path=Path("data") / "mlp_example_raw.pt",
    )
