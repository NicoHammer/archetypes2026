from pathlib import Path
import torch
from torch.utils.data import Dataset
from data_generation.label import Label
from config import config


class RNNDataset(Dataset):
    """Example sequential dataset: cumulative threshold crossing.

    Label is 1 if the cumulative sum of the sequence ever exceeds the threshold.
    Requires tracking running state: naturally sequential.
    TODO: replace with real archetype task.
    """

    def __init__(
        self,
        size: int = 1024,
        n: int | None = None,
        seed: int = 42,
        threshold: float = 5.0,
    ) -> None:
        self.size = size
        self.n = n if n is not None else config.data.input_dim
        self.seed = seed
        self.threshold = threshold

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, Label]:
        generator = torch.Generator().manual_seed(self.seed + idx)
        x = torch.randn(self.n, generator=generator)
        y = int(x.cumsum(dim=0).max() > self.threshold)
        return x, y, Label.SEQUENTIAL


def generate_rnn_dataset(
    num_samples: int,
    save_path: str | Path,
    n: int | None = None,
    seed: int = 42,
    threshold: float = 5.0,
) -> list[tuple[torch.Tensor, int, Label]]:
    """Generate and persist a sequential RNN dataset."""
    dataset = RNNDataset(size=num_samples, n=n, seed=seed, threshold=threshold)
    samples = [dataset[i] for i in range(num_samples)]
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(samples, output_path)
    return samples


if __name__ == "__main__":
    generate_rnn_dataset(
        num_samples=1024,
        save_path=Path("data") / "rnn_raw.pt",
    )