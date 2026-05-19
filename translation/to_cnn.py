import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pyts.image import GramianAngularField, MarkovTransitionField, RecurrencePlot

from config import config
from data_generation.label import Label

type RawSample = dict[str, Any] | Sequence[Any]
type CNNSample = tuple[torch.Tensor, int]
type SequentialMode = Literal["wang", "hatami"]


def _coerce_to_image_and_label(item: RawSample, seqMode: SequentialMode) -> CNNSample:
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

    if label == Label.SEQUENTIAL:
        res = None

        if seqMode == "hatami":
            # Hatami 2017
            rp = RecurrencePlot(threshold="point", percentage=20)
            X_rp = rp.fit_transform(x_tensor.reshape(1, -1))
            res = torch.from_numpy(X_rp).unsqueeze(1)
        else:
            # Wang 2015
            gaf = GramianAngularField()
            X_gaf = gaf.fit_transform(x_tensor.reshape(1, -1))
            X_gaf_torch = torch.from_numpy(X_gaf).float()

            mtf = MarkovTransitionField()
            X_mtf = mtf.fit_transform(x_tensor.reshape(1, -1))
            X_mtf_torch = torch.from_numpy(X_mtf).float()

            # Combine into 2 channels (MTF & GAF)
            res = torch.cat([X_gaf_torch, X_mtf_torch], dim=0)

        return res, int(y)
    elif label == Label.DEFAULT or label == Label.SPATIAL:
        # Reshape 1D vector to an 8x8 image with 1 channel (1, 8, 8)
        x_image = x_tensor.view(1, 8, 8)

        return x_image, int(y)


def translate_cnn_dataset(
    source_path: str | Path, target_path: str | Path, seqMode: SequentialMode = "wang"
) -> list[CNNSample]:
    """Translate a dataset into the CNN expected format: (1x8x8 image, binary label)."""
    source = Path(source_path)
    target = Path(target_path)

    loaded_data: Any = torch.load(source, weights_only=False)
    if not isinstance(loaded_data, Sequence):
        raise TypeError(f"Loaded data must be a sequence, got {type(loaded_data)}")

    translated: list[CNNSample] = []

    for item in loaded_data:
        x, y = _coerce_to_image_and_label(item, seqMode)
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
