from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from config import config
from data_generation.label import Label


class TransformerDataset(Dataset):
    """
    Key-value lookup task designed to require global pairwise attention.

    Each sample is a flat input_dim-dim vector built from exactly n_tokens records,
    each record being a token_dim-sized vector with the following structure:

        dims 0-2  : [type_flag, key_id, payload]
        dims 3+   : zeros (distractor noise after global noise is applied)

        type_flag : 0.0 = empty  |  0.5 = query  |  1.0 = kv-pair
        key_id    : one of K evenly-spaced values in (0, 1)
        payload   : 0.1 (negative class) or 0.9 (positive class)

    K kv-pair records, 1 query record, and n_tokens-K-1 empty records are placed
    at randomly shuffled token positions. The label is the payload of the kv-pair
    whose key_id matches the query's key_id.

    Gaussian noise (noise_std) is added to ALL dims after construction and the
    result is clipped to [0, 1]. The trailing zero dims become pure noise distractors,
    preventing models from using them as positional anchors.

    Token alignment: the flat vector reshapes exactly to (n_tokens, token_dim),
    matching the Transformer model's tokenization in models/transformer.py.
    """

    def __init__(
        self,
        size: int | None = None,
        n: int | None = None,
        n_tokens: int | None = None,
        K: int = 4,
        noise_std: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.size = size if size is not None else (config.data.num_samples + config.data.test_size)
        self.n = n if n is not None else config.data.input_dim
        self.n_tokens = n_tokens if n_tokens is not None else config.transformer.n_tokens
        self.K = K
        self.noise_std = noise_std
        self.seed = seed

        assert self.n % self.n_tokens == 0, "input_dim must be divisible by n_tokens"
        self.token_dim = self.n // self.n_tokens

        assert self.token_dim >= 3, "token_dim must be >= 3 to fit [type_flag, key_id, payload]"
        assert self.n_tokens >= K + 1, "n_tokens must be >= K + 1 (K kv-pairs + 1 query)"

        # Key IDs evenly spaced in (0, 1): e.g. [0.2, 0.4, 0.6, 0.8] for K=4
        self.key_ids = [(i + 1) / (K + 1) for i in range(K)]

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, Label]:
        rng = np.random.default_rng(self.seed + idx)

        # Sample a payload (0.1 or 0.9) for each key
        payloads = rng.choice([0.1, 0.9], size=self.K)

        # Choose which key becomes the query
        query_idx = int(rng.integers(0, self.K))
        query_key = self.key_ids[query_idx]
        label = 1 if payloads[query_idx] > 0.5 else 0

        # Build one record per token slot: [type_flag, key_id, payload, 0, 0, ...]
        pad = [0.0] * (self.token_dim - 3)
        records: list[list[float]] = []

        records.append([0.5, query_key, 0.5] + pad)                              # query
        for i in range(self.K):
            records.append([1.0, self.key_ids[i], float(payloads[i])] + pad)     # kv-pairs
        for _ in range(self.n_tokens - self.K - 1):
            records.append([0.0, 0.0, 0.0] + pad)                                # empty

        arr = np.array(records, dtype=np.float32)   # (n_tokens, token_dim)
        rng.shuffle(arr)                             # shuffle along token axis
        x = arr.flatten()                            # (input_dim,)

        x += rng.normal(0.0, self.noise_std, size=x.shape).astype(np.float32)
        x = np.clip(x, 0.0, 1.0)

        return torch.tensor(x, dtype=torch.float32), label, Label.TRANSFORMER


def generate_transformer_dataset(
    save_path: str | Path,
    num_samples: int | None = None,
    n: int | None = None,
    n_tokens: int | None = None,
    K: int = 4,
    noise_std: float = 0.05,
    seed: int = 42,
) -> list[tuple[torch.Tensor, int, Label]]:
    dataset = TransformerDataset(size=num_samples, n=n, n_tokens=n_tokens, K=K, noise_std=noise_std, seed=seed)
    samples = [dataset[i] for i in range(dataset.size)]
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(samples, save_path)
    return samples
