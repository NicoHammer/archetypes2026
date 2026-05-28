from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from config import config
from data_generation.label import Label


class XORDataset(Dataset):
    """
    Random-position XOR task for probing content-based routing in Transformers.

    Each sample contains exactly 2 signal tokens placed at uniformly random positions
    within a fixed-length sequence of n_tokens. The label is the XOR of the two signal
    values. All other tokens carry only noise.

    Token structure (token_dim dims):
        dim 0  : signal value — 0.1 (low) or 0.9 (high) for signal tokens, noise otherwise
        dim 1  : flag — 1.0 for signal tokens, 0.0 for noise tokens
        dims 2+: Gaussian noise N(0, noise_std), clipped to [0, 1]

    After token construction, Gaussian noise (noise_std) is added to ALL dims and the
    result is clipped to [0, 1]. This prevents models from exploiting exact threshold
    boundaries and mimics the noise model used in TransformerDataset.

    Why this defeats a fixed-weight MLP:
    With n_tokens=8 and 2 signal positions drawn uniformly at random, there are
    C(8,2)=28 distinct position pairs. The MLP sees a flat (input_dim,)-dim vector;
    the two signal dims change with every sample, so a single linear layer cannot
    attend to the right dims without attending to all of them—and summing over all
    flag dims does not disambiguate which two carry signal.

    Why a Transformer succeeds:
    Self-attention can route by content (flag dim ≈ 1.0) regardless of position,
    read the signal values from those tokens, and combine them to compute XOR.
    """

    def __init__(
        self,
        size: int = 1024,
        n: int | None = None,
        n_tokens: int | None = None,
        noise_std: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.size = size
        self.n = n if n is not None else config.data.input_dim
        self.n_tokens = n_tokens if n_tokens is not None else config.transformer.n_tokens
        self.noise_std = noise_std
        self.seed = seed

        assert self.n % self.n_tokens == 0, "input_dim must be divisible by n_tokens"
        self.token_dim = self.n // self.n_tokens
        assert self.n_tokens >= 3, "need at least 3 tokens (2 signal + 1 noise)"

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, Label]:
        rng = np.random.default_rng(self.seed + idx)

        signal_a = float(rng.choice([0.1, 0.9]))
        signal_b = float(rng.choice([0.1, 0.9]))
        label = int((signal_a > 0.5) ^ (signal_b > 0.5))

        # Build all tokens as zeros, then fill signal tokens
        arr = np.zeros((self.n_tokens, self.token_dim), dtype=np.float32)

        # Pick 2 distinct positions for the signal tokens
        pos_a, pos_b = rng.choice(self.n_tokens, size=2, replace=False)

        arr[pos_a, 0] = signal_a
        arr[pos_a, 1] = 1.0
        arr[pos_b, 0] = signal_b
        arr[pos_b, 1] = 1.0

        x = arr.flatten()
        x += rng.normal(0.0, self.noise_std, size=x.shape).astype(np.float32)
        x = np.clip(x, 0.0, 1.0)

        return torch.tensor(x, dtype=torch.float32), label, Label.TRANSFORMER


def generate_xor_dataset(
    num_samples: int,
    save_path: str | Path,
    n: int | None = None,
    n_tokens: int | None = None,
    noise_std: float = 0.05,
    seed: int = 42,
) -> list[tuple[torch.Tensor, int, Label]]:
    dataset = XORDataset(
        size=num_samples, n=n, n_tokens=n_tokens, noise_std=noise_std, seed=seed
    )
    samples = [dataset[i] for i in range(num_samples)]
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(samples, save_path)
    return samples
