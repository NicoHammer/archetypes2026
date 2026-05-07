from pathlib import Path

import torch
from torch.utils.data import Dataset

from config import config
from data_generation.label import Label

type RawCNNSample = tuple[torch.Tensor, int, Label]


class CNNDataset(Dataset[RawCNNSample]):
    """Procedural dataset for a CNN vs RNN baseline classification task.

    Task: Binary classification of deterministic 4x4 diagonal lines.
    Class 0: Slanted UP (bottom-left to top-right, e.g., '/')
    Class 1: Slanted DOWN (top-left to bottom-right, e.g., '\')

    Structure: Length is always exactly 4.
    Endpoints are guaranteed. 1 or 2 middle pixels are randomly included.
    """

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

        # Generate 8 x 8 background with Gaussian noise
        x = torch.randn(8, 8, generator=generator)

        # Random class, one up one down
        y = int(torch.rand(1, generator=generator).item() > 0.5)

        box_size = 4

        # Determine random starting position for the 4x4 box that will contain the line
        r_start = int(
            torch.randint(0, 8 - box_size + 1, (1,), generator=generator).item()
        )
        c_start = int(
            torch.randint(0, 8 - box_size + 1, (1,), generator=generator).item()
        )

        full_coords = []
        if y == 0:
            # Up /
            for i in range(box_size):
                full_coords.append(((box_size - 1) - i, i))
        else:
            # Down \
            for i in range(box_size):
                full_coords.append((i, i))

        endpoints = [full_coords[0], full_coords[-1]]

        middle_candidates = [full_coords[1], full_coords[2]]

        # Potentially cut out one middle point
        num_middle = int(torch.randint(1, 2, (1,), generator=generator).item())

        # Randomly select the middle pixels to keep
        perm = torch.randperm(2, generator=generator)
        chosen_middles = [middle_candidates[perm[i]] for i in range(num_middle)]

        final_coords = endpoints + chosen_middles

        for r_rel, c_rel in final_coords:
            x[r_start + r_rel, c_start + c_rel] += self.brightness

        x += torch.randn_like(x, generator=generator) * self.noise_std

        x_norm = (x - x.min()) / (x.max() - x.min())

        return x_norm.flatten(), y, Label.SPATIAL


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
        size=num_samples,
        n=n,
        noise_std=noise_std,
        seed=seed,
        brightness=brightness,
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
