from pathlib import Path
from typing import Any

import torch
from config import config


def _coerce_vector_and_label(item: Any) -> tuple[torch.Tensor, int]:
    if isinstance(item, dict):
        x = item.get("x")
        y = item.get("y")
    elif isinstance(item, (list, tuple)):
        if len(item) < 2:
            raise ValueError("Each sample must contain at least (x, y).")
        x, y = item[0], item[1]
    else:
        raise TypeError("Each sample must be a tuple/list or dict.")

    x_tensor = torch.as_tensor(x, dtype=torch.float32).flatten()

    if x_tensor.numel() != config.data.input_dim:
        raise ValueError(
            f"Expected {config.data.input_dim} features per sample, got {x_tensor.numel()}."
        )

    return x_tensor, int(y)


def translate_kan_dataset(
    source_path: str | Path, target_path: str | Path
) -> list[tuple[torch.Tensor, int]]:
    """Translate a dataset into the KAN expected format: (N-d vector, binary label)."""
    source = Path(source_path)
    target = Path(target_path)

    data = torch.load(source, weights_only=False)
    translated: list[tuple[torch.Tensor, int]] = []
    for item in data:
        x, y = _coerce_vector_and_label(item)
        translated.append((x, y))

    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(translated, target)
    return translated


if __name__ == "__main__":
    translate_kan_dataset(
        source_path=Path("data") / "kan_raw.pt",
        target_path=Path("data") / "kan.pt",
    )