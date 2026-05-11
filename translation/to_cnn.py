import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from config import config

type RawSample = dict[str, Any] | Sequence[Any]
type CNNSample = tuple[torch.Tensor, int]


def _coerce_to_image_and_label(item: RawSample) -> CNNSample:
    """Extract and validate the input and label from a raw sample."""
    x: Any
    y: Any
    label: Any = None

    if isinstance(item, dict):
        print(item)
        x = item.get("x")
        y = item.get("y")
        # CHECK if this works
        label = item.get("label")
    elif isinstance(item, (list, tuple)):
        if len(item) < 2:
            raise ValueError(
                f"Each sample must contain at least (x, y). Got length {len(item)}"
            )
        x, y, label = item[0], item[1], item[2]
    else:
        raise TypeError(f"Expected dict or Sequence, got {type(item)}")

    if x is None or y is None:
        raise ValueError("Sample is missing 'x' or 'y' data.")

    x_tensor = torch.as_tensor(x, dtype=torch.float32).flatten()

    if x_tensor.numel() != config.data.input_dim:
        raise ValueError(
            f"Expected {config.data.input_dim} features per sample, got {x_tensor.numel()}."
        )

    # TODO process label

    # Reshape 1D vector to an 8x8 image with 1 channel (1, 8, 8)
    x_image = x_tensor.view(1, 8, 8)

    return x_image, int(y)


def translate_cnn_dataset(
    source_path: str | Path, target_path: str | Path
) -> list[CNNSample]:
    """Translate a dataset into the CNN expected format: (1x8x8 image, binary label)."""
    source = Path(source_path)
    target = Path(target_path)

    loaded_data: Any = torch.load(source, weights_only=False)
    if not isinstance(loaded_data, Sequence):
        raise TypeError(f"Loaded data must be a sequence, got {type(loaded_data)}")

    translated: list[CNNSample] = []

    for item in loaded_data:
        x, y = _coerce_to_image_and_label(item)
        translated.append((x, 1 if y > 0 else 0))

    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(translated, target)
    return translated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Translate an archetype for the CNN.")
    parser.add_argument(
        "--archetype", type=str, default="spatial", help="The archetype to translate"
    )
    args = parser.parse_args()

    translate_cnn_dataset(
        source_path=Path("data") / f"{args.archetype}_raw.pt",
        target_path=Path("data") / f"{args.archetype}_to_cnn.pt",
    )
