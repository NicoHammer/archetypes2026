from pathlib import Path

import torch

from config import config


def translate_transformer_dataset(
    source_path: str | Path, target_path: str | Path
) -> list[tuple[torch.Tensor, int]]:
    """Translate raw transformer archetype data to (N-d vector, binary label)."""
    source = Path(source_path)
    target = Path(target_path)

    data = torch.load(source, weights_only=False)
    translated: list[tuple[torch.Tensor, int]] = []

    for item in data:
        x, y = item[0], item[1]
        x_tensor = torch.as_tensor(x, dtype=torch.float32).flatten()

        if x_tensor.numel() != config.data.input_dim:
            raise ValueError(
                f"Expected {config.data.input_dim} features per sample, got {x_tensor.numel()}."
            )

        translated.append((x_tensor, int(y)))

    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(translated, target)
    return translated
