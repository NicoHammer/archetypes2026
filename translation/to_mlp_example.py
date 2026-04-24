import argparse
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


def translate_mlp_example_dataset(
    source_path: str | Path, target_path: str | Path
) -> list[tuple[torch.Tensor, int]]:
    """Translate a dataset into the MLP expected format: (N-d vector, binary label)."""
    source = Path(source_path)
    target = Path(target_path)

    data = torch.load(source, weights_only=False)
    translated: list[tuple[torch.Tensor, int]] = []
    for item in data:
        x, y = _coerce_vector_and_label(item)
        translated.append((x, 1 if y > 0 else 0))

    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(translated, target)
    return translated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Translate an archetype for the MLP.")
    parser.add_argument(
        "--archetype",
        type=str,
        default="mlp_example",
        help="The archetype to translate",
    )
    args = parser.parse_args()

    translate_mlp_example_dataset(
        source_path=Path("data") / f"{args.archetype}_raw.pt",
        target_path=Path("data") / f"{args.archetype}_to_mlp.pt",
    )
