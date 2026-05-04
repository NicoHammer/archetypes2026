from pathlib import Path

import torch
from torch.utils.data import Dataset

from config import config
from data_generation.label import Label

type RawCNNSample = tuple[torch.Tensor, int, Label]


class CNNDataset(Dataset[RawCNNSample]):
    """Procedural dataset for a simple CNN baseline classification task."""

    def __init__(
        self,
        size: int = 1024,
        n: int | None = None,
        noise_std: float = 0.15,
        seed: int = 42,
        brightness: float = 3.0,
    ) -> None:
        self.size = size
        self.n = n if n is not None else config.data.input_dim
        self.noise_std = noise_std
        self.seed = seed
        self.brightness = brightness

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> RawCNNSample:
        generator = torch.Generator().manual_seed(self.seed + idx)

        # Generate 8 x 8 image with Gaussian noise
        # So we can model some spatial relationships
        x = torch.randn(8, 8, generator=generator)

        # Random class
        y = int(torch.rand(1, generator=generator).item() > 0.5)

        pos = int(torch.randint(0, 8, (1,), generator=generator).item())
        start = int(torch.randint(0, 5, (1,), generator=generator).item())

        # Add horizontal or vertical bar so the CNN can recognize it
        # TODO: make this more interesting/leverage the CNN's inductive biases better
        # Just a testing example
        if y == 0:
            x[pos, start : start + 4] += self.brightness
        else:
            x[start : start + 4, pos] += self.brightness

        # More noise :)
        x += torch.randn_like(x, generator=generator) * self.noise_std

        x_norm = (x - x.min()) / (x.max() - x.min())

        # Convert back to (64,), so other models can use it as well (global standard)
        return x.flatten(), y, Label.SPATIAL


def generate_cnn_dataset(
    num_samples: int,
    save_path: str | Path,
    n: int | None = None,
    noise_std: float = 0.15,
    seed: int = 42,
    brightness: float = 3.0,
) -> list[RawCNNSample]:
    """Generate and persist a procedural CNN example dataset."""
    dataset = CNNDataset(
        size=num_samples, n=n, noise_std=noise_std, seed=seed, brightness=brightness
    )
    samples: list[RawCNNSample] = [dataset[i] for i in range(num_samples)]

    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(samples, output_path)
    return samples


if __name__ == "__main__":
    generate_cnn_dataset(
        num_samples=1024,
        save_path=Path("data") / "cnn_raw.pt",
    )
