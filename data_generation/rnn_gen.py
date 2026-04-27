from pathlib import Path
import torch
from torch.utils.data import Dataset
from data_generation.label import Label
from config import config


class RNNDataset(Dataset):
    """Placeholder sequential dataset. TODO: replace with real archetype task."""

    def __init__(self, size: int = 1024, n: int | None = None, seed: int = 42) -> None:
        self.size = size
        self.n = n if n is not None else config.data.input_dim
        self.seed = seed

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, Label]:
        generator = torch.Generator().manual_seed(self.seed + idx)
        x = torch.randn(self.n, generator=generator)
        y = int(x[:self.n // 2].mean() > x[self.n // 2:].mean())
        return x, y, Label.SEQUENTIAL


def generate_rnn_dataset(
    num_samples: int,
    save_path: str | Path,
    n: int | None = None,
    seed: int = 42,
) -> list[tuple[torch.Tensor, int, Label]]:
    dataset = RNNDataset(size=num_samples, n=n, seed=seed)
    samples = [dataset[i] for i in range(num_samples)]
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(samples, output_path)
    return samples


if __name__ == "__main__":
    generate_rnn_dataset(num_samples=1024, save_path=Path("data") / "rnn_raw.pt")