from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from config import config
from data_generation.label import Label


class PairwiseDirectionDataset(Dataset):
    """
    Pairwise direction task (exp-004).

    Each sample contains exactly 2 signal tokens at uniformly random positions
    within a fixed-length sequence of n_tokens. The label is determined by the
    sign of the dot product between the two signal token content vectors.

    Token structure (token_dim dims):
        dim 0  : flag — 1.0 for signal tokens, 0.0 for noise tokens
        dim 1-3: content — random unit vector ∈ R³, mapped to [0,1]³ via (v+1)/2
                           for signal tokens; ≈0.5 (near-zero) for noise tokens
        dim 4+ : unused (zero-padded, receives global noise)

    Signal content is generated as a random unit vector in R³ and stored as
    (v+1)/2 ∈ [0,1]³. The label is computed on the original vectors BEFORE
    the [0,1] mapping, so the geometric relationship is preserved.

    Label:
        1 if content_A · content_B > 0  (same hemisphere)
        0 if content_A · content_B < 0  (opposite hemispheres)

    Class balance: P(a·b > 0) = 0.5 exactly for uniform random unit vectors
    in R³ (by antipodal symmetry).

    Why this defeats a fixed-weight MLP:
    The label sign(a·b) is a quadratic function of the input at UNKNOWN positions,
    and the content vectors are random per sample (no fixed discriminant direction).
    No linear combination of the flat input determines the label — the sum
    trick used in exp-003 (XOR with scalar signals) does not apply here.

    Why a Transformer succeeds:
    Self-attention between the two signal tokens computes content_A · content_B
    via the QK^T dot product. With 2 layers the CLS token reads the relationship.
    """

    def __init__(
        self,
        size: int = 1024,
        n: int | None = None,
        n_tokens: int | None = None,
        noise_std: float = 0.02,
        seed: int = 42,
    ) -> None:
        self.size = size
        self.n = n if n is not None else config.data.input_dim
        self.n_tokens = n_tokens if n_tokens is not None else config.transformer.n_tokens
        self.noise_std = noise_std
        self.seed = seed

        assert self.n % self.n_tokens == 0, "input_dim must be divisible by n_tokens"
        self.token_dim = self.n // self.n_tokens
        assert self.token_dim >= 4, "token_dim must be >= 4 for [flag, x, y, z]"
        assert self.n_tokens >= 3, "need at least 3 tokens (2 signal + 1 noise)"

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, Label]:
        rng = np.random.default_rng(self.seed + idx)

        def _random_unit(rng: np.random.Generator) -> np.ndarray:
            v = rng.standard_normal(3).astype(np.float32)
            return v / (np.linalg.norm(v) + 1e-8)

        dir_a = _random_unit(rng)
        dir_b = _random_unit(rng)
        label = int(float(np.dot(dir_a, dir_b)) > 0)

        # Map unit vectors from [-1,1]³ to [0,1]³ for storage
        content_a = (dir_a + 1.0) / 2.0
        content_b = (dir_b + 1.0) / 2.0

        # Build token array: noise tokens start at 0.5 (centre of [0,1])
        arr = np.full((self.n_tokens, self.token_dim), 0.5, dtype=np.float32)
        arr[:, 0] = 0.0  # all flags off by default

        pos_a, pos_b = rng.choice(self.n_tokens, size=2, replace=False)

        arr[pos_a, 0] = 1.0
        arr[pos_a, 1:4] = content_a

        arr[pos_b, 0] = 1.0
        arr[pos_b, 1:4] = content_b

        x = arr.flatten()
        x += rng.normal(0.0, self.noise_std, size=x.shape).astype(np.float32)
        x = np.clip(x, 0.0, 1.0)

        return torch.tensor(x, dtype=torch.float32), label, Label.TRANSFORMER


def generate_pairwise_dir_dataset(
    num_samples: int,
    save_path: str | Path,
    n: int | None = None,
    n_tokens: int | None = None,
    noise_std: float = 0.02,
    seed: int = 42,
) -> list[tuple[torch.Tensor, int, Label]]:
    dataset = PairwiseDirectionDataset(
        size=num_samples, n=n, n_tokens=n_tokens, noise_std=noise_std, seed=seed
    )
    samples = [dataset[i] for i in range(num_samples)]
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(samples, save_path)
    return samples
