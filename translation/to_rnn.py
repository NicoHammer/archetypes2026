import argparse
from pathlib import Path
from typing import Any
import torch
from config import config
from data_generation.label import Label


def _coerce_to_sequence_and_label(item: Any) -> tuple[torch.Tensor, int]:
    if isinstance(item, (list, tuple)) and len(item) == 3:
        x_raw, y_raw, datatype = item
    else:
        raise TypeError("Expected tuple/list of length 3: (vector, label, datatype).")

    x_tensor = torch.as_tensor(x_raw, dtype=torch.float32).flatten()
    if x_tensor.numel() != config.data.input_dim:
        raise ValueError(
            f"Expected {config.data.input_dim} features, got {x_tensor.numel()}."
        )

    if datatype == Label.SEQUENTIAL:
        x_reshaped = x_tensor.view(-1, 2)
    elif datatype in (Label.SPATIAL, Label.RELATIONAL):
        grid_size = int(config.data.input_dim**0.5)
        x_reshaped = x_tensor.view(grid_size, grid_size)
    elif datatype == Label.TRANSFORMER:
        # Strip the padding off the end (e.g. 64 -> 63) so it divides by 3
        valid_len = (config.data.input_dim // 3) * 3
        x_reshaped = x_tensor[:valid_len].view(-1, 3)
    elif datatype == Label.DEFAULT:
        x_reshaped = x_tensor.unsqueeze(1)
    else:
        raise NotImplementedError(
            f"Translation for {datatype.name} not yet implemented."
        )

    return x_reshaped, int(y_raw)


def translate_rnn_dataset(
    source_path: str | Path,
    target_path: str | Path,
) -> list[tuple[torch.Tensor, int]]:
    """RNN translation: reshape 1D vector into a sequence based on the archetype."""
    data = torch.load(Path(source_path), weights_only=False)
    translated: list[tuple[torch.Tensor, int]] = []

    for item in data:
        x, y = _coerce_to_sequence_and_label(item)
        translated.append((x, 1 if y > 0 else 0))

    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(translated, target)
    return translated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Translate an archetype for the RNN.")
    parser.add_argument(
        "--archetype", type=str, default="sequential", help="The archetype to translate"
    )
    args = parser.parse_args()

    translate_rnn_dataset(
        source_path=Path("data") / f"{args.archetype}_raw.pt",
        target_path=Path("data") / f"{args.archetype}_to_rnn.pt",
    )