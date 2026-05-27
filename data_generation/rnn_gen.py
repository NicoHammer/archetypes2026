from pathlib import Path
import torch
from torch.utils.data import Dataset
from data_generation.label import Label
from config import config
from enum import Enum


class RNNTask(Enum):
    CUMSUM = "cumsum"
    ZERO_PADDED = "zero_padded"
    TREND_STOP = "trend_stop"
    COMPLEX_FEATURES = "complex_features"


class RNNDataset(Dataset):
    """Procedural dataset for sequential logic containing multiple variations
    based on the research group's feedback progression."""

    def __init__(
        self,
        size: int | None = None,
        n: int | None = None,
        seed: int = 42,
        task: RNNTask = RNNTask.COMPLEX_FEATURES,
    ) -> None:
        self.size = size if size is not None else (config.data.num_samples + config.data.test_size)
        self.n = n if n is not None else config.data.input_dim
        self.seq_len = self.n // 2
        self.seed = seed
        self.task = task

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, Label]:
        generator = torch.Generator().manual_seed(self.seed + idx)
        
        if self.task == RNNTask.CUMSUM:
            values = torch.randn(self.seq_len, generator=generator)
            mask = torch.zeros(self.seq_len)  # Dummy second feature
            y = int(values.cumsum(dim=0).max() > 5.0)
            x = torch.stack([values, mask], dim=1).flatten()
            return x, y, Label.SEQUENTIAL

        elif self.task == RNNTask.ZERO_PADDED:
            L = int(torch.randint(5, self.seq_len - 2, (1,), generator=generator).item())
            values = torch.randn(self.seq_len, generator=generator)
            values[L:] = 0.0  # Zero padding
            
            pos_count = (values > 0).sum()
            neg_count = (values < 0).sum()
            y = int(pos_count > neg_count)
            
            mask = torch.zeros(self.seq_len)
            mask[:L] = 1.0  # Mark valid steps
            
            x = torch.stack([values, mask], dim=1).flatten()
            return x, y, Label.SEQUENTIAL

        elif self.task == RNNTask.TREND_STOP:
            L = int(torch.randint(5, self.seq_len - 2, (1,), generator=generator).item())
            # Trend: Random walk
            values = torch.randn(self.seq_len, generator=generator).cumsum(dim=0)
            
            stop_event = torch.zeros(self.seq_len)
            stop_event[L] = 1.0
            
            pos_count = (values[:L] > 0).sum()
            neg_count = (values[:L] < 0).sum()
            y = int(pos_count > neg_count)
            
            # Uncorrelated Adversarial Trap: Huge noise, random sign.
            trap_sign = 1.0 if torch.rand(1, generator=generator).item() > 0.5 else -1.0
            values[L+1:] = trap_sign * (torch.abs(values[L+1:]) + 5.0)
                
            x = torch.stack([values, stop_event], dim=1).flatten()
            return x, y, Label.SEQUENTIAL

        elif self.task == RNNTask.COMPLEX_FEATURES:
            values = torch.rand(self.seq_len, generator=generator) * 2.0 - 1.0
            commands = torch.randint(-1, 2, (self.seq_len,), generator=generator).float()
            
            tally = (values * commands).sum()
            y = int(tally > 0.0)
            
            x = torch.stack([values, commands], dim=1).flatten()
            return x, y, Label.SEQUENTIAL

        else:
            raise ValueError(f"Unknown task {self.task}")


def generate_rnn_dataset(
    num_samples: int,
    save_path: str | Path,
    n: int | None = None,
    seed: int = 42,
    task: RNNTask = RNNTask.COMPLEX_FEATURES,
) -> list[tuple[torch.Tensor, int, Label]]:
    """Generate and persist a sequential RNN dataset."""
    dataset = RNNDataset(size=num_samples, n=n, seed=seed, task=task)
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