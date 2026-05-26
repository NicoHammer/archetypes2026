from enum import Enum
from pathlib import Path

import torch
from torch.utils.data import Dataset

from config import config
from data_generation.label import Label


class CNNPattern(Enum):
    # (type, allow_missing, allow_randomized, allow_distraction)
    HV_LINES = ("hv", False, False)
    HV_LINES_MISSING = ("hv", True, False)
    HV_LINES_RANDOMIZED = ("hv", False, True)
    HV_LINES_MISSING_RANDOMIZED = ("hv", True, True)

    DIAGONAL = ("diagonal", False, False)
    DIAGONAL_MISSING = ("diagonal", True, False)
    DIAGONAL_RANDOMIZED = ("diagonal", False, True)
    DIAGONAL_MISSING_RANDOMIZED = ("diagonal", True, True)

    def __init__(self, type: str, allow_missing: bool, allow_randomized: bool):
        self.type = type
        self.allow_missing = allow_missing
        self.allow_randomized = allow_randomized


type RawCNNSample = tuple[torch.Tensor, int, Label]


class CNNDataset(Dataset[RawCNNSample]):
    """Procedural dataset for a CNN classification task with multiple pattern types."""

    def __init__(
        self,
        size: int | None = None,
        n: int | None = None,
        noise_std: float = 0.15,
        seed: int = 42,
        brightness: float = 3.0,
        pattern: CNNPattern = CNNPattern.DIAGONAL_MISSING,
        distraction: bool = False,
        line_length: int = 3,
    ) -> None:
        if line_length not in (3, 4):
            raise ValueError(f"line_length must be 3 or 4, got {line_length}")

        self.size = size if size is not None else (config.data.num_samples + config.data.test_size)
        self.noise_std = noise_std
        self.seed = seed
        self.brightness = brightness
        self.pattern = pattern
        self.distraction = distraction
        self.line_length = line_length

    def __len__(self) -> int:
        return self.size

    def _apply_missing_logic(
        self,
        coords: list[tuple[int, int]],
        generator: torch.Generator,
    ) -> list[tuple[int, int]]:
        """Helper to randomly cut out middle pixel(s) of a line.

        For length 3: one middle pixel, 50% chance to drop it.
        For length 4: two middle pixels (indices 1 and 2), each independently
                      dropped with 50% probability.
        """
        if not self.pattern.allow_missing or len(coords) < 3:
            return coords

        endpoints = [coords[0], coords[-1]]
        middle_candidates = coords[1:-1]

        kept_middles = [
            pt
            for pt in middle_candidates
            if torch.rand(1, generator=generator).item() > 0.6667
        ]

        return endpoints + kept_middles

    def _apply_randomized_logic(
        self,
        coords: list[tuple[int, int]],
        generator: torch.Generator,
        y: int,
    ) -> list[tuple[int, int]]:
        """Helper to shift middle pixel(s).

        For length 3: shifts index 1.
        For length 4: shifts indices 1 and 2 independently.
        """
        if len(coords) < 3:
            return coords

        new_coords = list(coords)
        middle_indices = range(1, len(new_coords) - 1)  # [1] or [1, 2]

        for idx in middle_indices:
            r, c = new_coords[idx]
            if self.pattern.type == "hv":
                # horizontal & vertical shifts
                shift = int(torch.randint(-1, 2, (1,), generator=generator).item())
                new_coords[idx] = (max(0, min(7, r + shift)), c)

            elif self.pattern.type == "diagonal":
                # Only horizontal/vertical adjustments to shift off the diagonal
                dc = 0

                # 2/3 chance to stay in place, 1/3 chance to shift
                if torch.rand(1, generator=generator).item() > 0.66:
                    if torch.rand(1, generator=generator).item() > 0.5:
                        dc = 1  # right
                    else:
                        dc = -1  # left

                new_coords[idx] = (max(0, min(7, r)), max(0, min(7, c + dc)))

        return new_coords

    def _get_hv_lines(
        self, generator: torch.Generator
    ) -> tuple[list[tuple[int, int]], int]:
        """Horizontal or vertical class, line of self.line_length pixels wide."""
        y = int(torch.rand(1, generator=generator).item() > 0.5)
        length = self.line_length

        full_coords = []
        if y == 0:  # Horizontal
            r = int(torch.randint(0, 8, (1,), generator=generator).item())

            # Valid column start positions: 0 to (8 - length)
            c_start = int(
                torch.randint(0, 8 - length + 1, (1,), generator=generator).item()
            )
            for i in range(length):
                full_coords.append((r, c_start + i))
        else:  # Vertical
            c = int(torch.randint(0, 8, (1,), generator=generator).item())

            # Valid row start positions: 0 to (8 - length)
            r_start = int(
                torch.randint(0, 8 - length + 1, (1,), generator=generator).item()
            )
            for i in range(length):
                full_coords.append((r_start + i, c))

        if self.pattern.allow_randomized:
            full_coords = self._apply_randomized_logic(full_coords, generator, y)

        final_coords = self._apply_missing_logic(full_coords, generator)

        return final_coords, y

    def _get_diagonal(
        self, generator: torch.Generator
    ) -> tuple[list[tuple[int, int]], int]:
        """Class 0: up (/), Class 1: down (\\) of self.line_length pixels."""

        y = int(torch.rand(1, generator=generator).item() > 0.5)
        box_size = self.line_length

        r_start = int(
            torch.randint(0, 8 - box_size + 1, (1,), generator=generator).item()
        )
        c_start = int(
            torch.randint(0, 8 - box_size + 1, (1,), generator=generator).item()
        )

        full_coords_rel = []
        if y == 0:  # Up /
            for i in range(box_size):
                full_coords_rel.append(((box_size - 1) - i, i))
        else:  # Down \
            for i in range(box_size):
                full_coords_rel.append((i, i))

        full_coords = [(r_start + r, c_start + c) for r, c in full_coords_rel]

        if self.pattern.allow_randomized:
            full_coords = self._apply_randomized_logic(full_coords, generator, y)

        final_coords = self._apply_missing_logic(full_coords, generator)
        return final_coords, y

    def __getitem__(self, idx: int) -> RawCNNSample:
        generator = torch.Generator().manual_seed(self.seed + idx)

        x = torch.randn(8, 8, generator=generator)

        # Pattern generation
        if self.pattern.type == "hv":
            coords, y = self._get_hv_lines(generator)
        elif self.pattern.type == "diagonal":
            coords, y = self._get_diagonal(generator)
        else:
            raise ValueError(f"Unknown pattern type: {self.pattern.type}")

        # Make the pattern brighter to show the pattern
        for r, c in coords:
            x[r, c] += self.brightness

        if self.distraction:
            # Get all pixels that aren't in the pattern above
            signal_set = set(coords)
            candidates = [
                (r, c) for r in range(8) for c in range(8) if (r, c) not in signal_set
            ]

            # Pick 1 to 4 distractors
            num_distractors = int(torch.randint(1, 5, (1,), generator=generator).item())

            perm = torch.randperm(len(candidates), generator=generator)
            chosen = [
                candidates[perm[i].item()]
                for i in range(min(num_distractors, len(candidates)))
            ]

            for r, c in chosen:
                x[r, c] += self.brightness

        # Add more noise & normalize
        x += torch.randn(x.size(), generator=generator) * self.noise_std
        x_norm = (x - x.min()) / (x.max() - x.min())

        return x_norm.flatten(), y, Label.SPATIAL


def generate_cnn_dataset(
    save_path: str | Path,
    n: int | None = None,
    noise_std: float = 0.15,
    seed: int = 42,
    brightness: float = 3.0,
    pattern: CNNPattern = CNNPattern.HV_LINES,
    distraction: bool = False,
    num_samples: int | None = None,
    line_length: int = 3,
) -> list[RawCNNSample]:
    """Generate and persist a procedural CNN example dataset."""
    dataset = CNNDataset(
        n=n,
        noise_std=noise_std,
        seed=seed,
        brightness=brightness,
        pattern=pattern,
        distraction=distraction,
        size=num_samples,
        line_length=line_length,
    )
    samples: list[RawCNNSample] = [dataset[i] for i in range(dataset.size)]

    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(samples, output_path)
    return samples


if __name__ == "__main__":
    generate_cnn_dataset(
        save_path=Path("data") / "cnn_raw.pt",
        pattern=CNNPattern.DIAGONAL_MISSING,
        line_length=3,
    )
