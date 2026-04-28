from math import pi
from pathlib import Path

import torch
from torch.utils.data import Dataset

from data_generation.label import Label
from config import config


class KANDataset(Dataset):
    """Procedural dataset for KAN classification using x, y, and result segments."""

    def __init__(
        self,
        size: int = 1024,
        seed: int = 42,
        x_dim: int | None = None,
        y_dim: int | None = None,
        result_dim: int | None = None,
    ) -> None:
        self.size = size
        self.seed = seed
        self.total_dim = config.data.input_dim
        self.y_dim = 1 if y_dim is None else y_dim
        self.result_dim = 1 if result_dim is None else result_dim
        self.x_dim = (
            self.total_dim - self.y_dim - self.result_dim
            if x_dim is None
            else x_dim
        )

        if self.x_dim + self.y_dim + self.result_dim > self.total_dim:
            raise ValueError(
                "KAN dataset dimensions exceed config.data.input_dim"
            )

        self.padding_dim = self.total_dim - (self.x_dim + self.y_dim + self.result_dim)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, Label]:
        generator = torch.Generator().manual_seed(self.seed + idx)

        # normalize x and y to [-2, 2] because that's where it's defined
        x_scalar = torch.rand(1, generator=generator) * 4.0 - 2.0
        y_scalar = torch.rand(1, generator=generator) * 4.0 - 2.0
        target_value = torch.exp(torch.sin(pi * x_scalar)) + y_scalar**2

        # answer is either correct or random value within the range [1/e, 7 + 1/e]
        # theorertical range is [1/e, inf)]
        is_answer = idx % 2 == 0
        if is_answer:
            result_scalar = target_value
        else:
            result_scalar = torch.rand(1, generator=generator) * 7.0 + 1/torch.exp(torch.tensor(1.0))

        x_features = torch.rand(self.x_dim, generator=generator) * 2.0 - 1.0
        if self.x_dim > 0:
            x_features[0] = x_scalar.item()

        y_features = torch.full((self.y_dim,), float(y_scalar.item()))
        result_features = torch.full((self.result_dim,), float(result_scalar.item()))
        padding = torch.zeros(self.padding_dim)

        features = torch.cat([x_features, y_features, result_features, padding], dim=0)
        label = int(is_answer)

        return features, label, Label.MATHEMATICAL


def generate_kan_dataset(
    num_samples: int,
    save_path: str | Path,
    seed: int = 42,
    x_dim: int | None = None,
    y_dim: int | None = None,
    result_dim: int | None = None,
) -> list[tuple[torch.Tensor, int, Label]]:
    """Generate and persist a balanced KAN dataset for equation-answer classification."""
    dataset = KANDataset(
        size=num_samples,
        seed=seed,
        x_dim=x_dim,
        y_dim=y_dim,
        result_dim=result_dim,
    )
    samples = [dataset[i] for i in range(num_samples)]

    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(num_samples, generator=generator).tolist()
    shuffled_samples = [samples[i] for i in order]

    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(shuffled_samples, output_path)
    return shuffled_samples


if __name__ == "__main__":
    generate_kan_dataset(
        num_samples=1024,
        save_path=Path("data") / "kan_raw.pt",
    )
