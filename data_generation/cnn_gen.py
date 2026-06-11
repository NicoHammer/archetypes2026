from enum import Enum
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.utils.data import Dataset

from config import config
from data_generation.label import Label


class CNNPattern(Enum):
    HV_LINES = "Horizontal & Vertical"
    DIAGONAL = "Diagonal"

    SMILEY = "Smiley"
    PARALLEL_DIAGONAL = "Parallel Diagonal"

    def __init__(self, type: str) -> None:
        self.type = type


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
        pattern: CNNPattern = CNNPattern.PARALLEL_DIAGONAL,
        distraction: bool = False,
        line_length: int = 3,
    ) -> None:
        self.size = (
            size
            if size is not None
            else (config.data.num_samples + config.data.test_size)
        )
        self.noise_std = noise_std
        self.seed = seed
        self.brightness = brightness
        self.pattern = pattern
        self.distraction = distraction
        self.line_length = line_length

    def __len__(self) -> int:
        return self.size

    def _get_hv_lines(
        self, generator: torch.Generator
    ) -> tuple[list[tuple[int, int]], int]:
        """Horizontal or vertical class"""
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

        return full_coords, y

    def _get_diagonal(
        self, generator: torch.Generator
    ) -> tuple[list[tuple[int, int]], int]:
        """Class 0: up (/), Class 1: down (\\). Either 3 or 4 long"""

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

        return full_coords, y

    def _get_smiley(
        self, generator: torch.Generator
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]], int]:
        """
        Class 0: eyes above mouth
        Class 1: mouth above eyes
        """
        y = int(torch.randint(0, 2, (1,), generator=generator).item())

        row_gap = int(torch.randint(1, 2, (1,), generator=generator).item())
        pair_span = row_gap + 2

        top_min = 0
        top_max = 7 - pair_span + 1
        top_row = int(
            torch.randint(top_min, top_max + 1, (1,), generator=generator).item()
        )
        bottom_row = top_row + pair_span - 1

        if y == 0:
            eye_row = top_row
            mouth_row = bottom_row
        else:
            mouth_row = top_row
            eye_row = bottom_row

        col_gap = 2
        left_eye_col = int(
            torch.randint(0, 8 - col_gap, (1,), generator=generator).item()
        )
        right_eye_col = left_eye_col + col_gap
        eye_coords = [(eye_row, left_eye_col), (eye_row, right_eye_col)]

        mouth_center = left_eye_col + (col_gap // 2)
        mouth_coords = [(mouth_row, mouth_center + dc) for dc in [-1, 0, 1]]

        return eye_coords, mouth_coords, y

    def _get_parallel_diagonal(
        self, generator: torch.Generator
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]], int]:
        """Generates two parallel diagonals

        Class 0: Parallel
        Class 1: not parallel
        gap of 1 to make it easier for cnns (separates patterns)
        """
        long_dir = torch.randint(0, 2, (1,), generator=generator).item()
        y = torch.randint(0, 2, (1,), generator=generator).item()
        short_dir = long_dir if y == 0 else 1 - long_dir

        # Generate a line, either up or down
        # Used for both the long and short diagonals
        def get_line(
            length: int, direction: int, r_start: int, c_start: int
        ) -> list[tuple[int, int]]:
            return [
                (
                    r_start + (length - 1 - i) if direction == 0 else r_start + i,
                    c_start + i,
                )
                for i in range(length)
            ]

        # long diagonal, placed randomly within bounds
        # ends with 5, to ensure the short diagonal doesn't go out of bounds
        long_r = torch.randint(0, 6, (1,), generator=generator).item()
        long_c = torch.randint(0, 6, (1,), generator=generator).item()
        long_coords = get_line(3, long_dir, long_r, long_c)

        long_rows = [r for r, c in long_coords]
        long_cols = [c for r, c in long_coords]

        gap = 1
        # Create forbidden zone, just the main diagonal with a gap of one
        min_r, max_r = min(long_rows) - gap, max(long_rows) + gap
        min_c, max_c = min(long_cols) - gap, max(long_cols) + gap

        valid_starts = []
        for r in range(7):
            for c in range(7):
                short_min_r, short_max_r = r, r + 1
                short_min_c, short_max_c = c, c + 1

                # Short diagonal can't start in forbidden zone, or end in forbidden zone
                row_overlap = (short_min_r <= max_r) and (short_max_r >= min_r)
                col_overlap = (short_min_c <= max_c) and (short_max_c >= min_c)

                if not (row_overlap and col_overlap):
                    valid_starts.append((r, c))

        idx = torch.randperm(len(valid_starts), generator=generator)[0].item()
        short_r, short_c = valid_starts[idx]
        short_coords = get_line(2, short_dir, short_r, short_c)

        return long_coords, short_coords, int(y)

    def __getitem__(self, idx: int) -> RawCNNSample:
        generator = torch.Generator().manual_seed(self.seed + idx)

        x = torch.randn(8, 8, generator=generator)

        # Pattern generation routing
        if self.pattern == CNNPattern.HV_LINES:
            coords, y = self._get_hv_lines(generator)

            for r, c in coords:
                x[r, c] += self.brightness

        elif self.pattern == CNNPattern.DIAGONAL:
            coords, y = self._get_diagonal(generator)
            for r, c in coords:
                x[r, c] += self.brightness

        elif self.pattern == CNNPattern.SMILEY:
            eye_coords, mouth_coords, y = self._get_smiley(generator)
            coords = eye_coords + mouth_coords

            for r, c in eye_coords:
                x[r, c] += self.brightness * 1.5

            for r, c in mouth_coords:
                x[r, c] += self.brightness
        elif self.pattern == CNNPattern.PARALLEL_DIAGONAL:
            long_coords, short_coords, y = self._get_parallel_diagonal(generator)
            coords = long_coords + short_coords

            for r, c in long_coords:
                x[r, c] += self.brightness

            # Boost short coords to make it stand out for the cnn
            # (so the cnn can distinguish easier between the two)
            # Saves some trouble
            for r, c in short_coords:
                x[r, c] += self.brightness * 1.5
        else:
            raise ValueError(f"Unknown pattern type: {self.pattern.type}")

        # Distraction Logic
        if self.distraction:
            candidates = []
            for r in range(8):
                for c in range(8):
                    is_too_close = any(
                        max(abs(r - pr), abs(c - pc)) <= 1 for pr, pc in coords
                    )

                    if not is_too_close:
                        candidates.append((r, c))

            num_distractors = int(torch.randint(1, 9, (1,), generator=generator).item())

            if candidates:
                perm = torch.randperm(len(candidates), generator=generator)
                chosen = [
                    candidates[perm[i].item()]
                    for i in range(min(num_distractors, len(candidates)))
                ]

                for r, c in chosen:
                    x[r, c] += self.brightness / 1.5

        # Add noise & normalize
        x += torch.randn(x.size(), generator=generator) * self.noise_std
        x_norm = (x - x.min()) / (x.max() - x.min())

        return x_norm.flatten(), y, Label.SPATIAL


class SpatialConfig(NamedTuple):
    primary: list[tuple[int, int]]
    secondary: list[tuple[int, int]]
    y: int


def _diagonal_line(
    length: int, direction: int, row_start: int, col_start: int
) -> list[tuple[int, int]]:
    # For example:
    # row = 0, col = 0
    # So, up diagonal starts at (2, 0), then (1, 1), then (0, 2) ROW INDEX FIRST
    # So row_start = 0, (2 - 0) = 2
    # Then, row_start = 0, (2 - 1) = 1
    # Then, row_start = 0, (2 - 2) = 0
    # For col it is obvious
    # up = [(row_start + (2 - i), col_start + i) for i in range(3)]

    # Down diagonal just adds 1 to both indices to go down
    # down = [(row_start + i, col_start + i) for i in range(3)]
    # Those two directions are merged here
    return [
        (
            row_start + (length - 1 - i) if direction == 0 else row_start + i,
            col_start + i,
        )
        for i in range(length)
    ]


def enumerate_configs(pattern: CNNPattern) -> list[SpatialConfig]:
    configs = []

    if pattern == CNNPattern.HV_LINES:
        # horizontal
        for row in range(8):
            for col_start in range(
                6
            ):  # range of 6 as we have a line of three, in a grid of 8, so it can only be placed in cols [0, 1, 2, 3, 4, 5]
                coords = [
                    (row, col_start + i) for i in range(3)
                ]  # iterate three times to place 3 pixels
                configs.append(SpatialConfig(primary=coords, secondary=[], y=0))

        # vertical
        for col in range(8):
            for row_start in range(
                6
            ):  # range of 6 as we have a line of three, in a grid of 8, so it can only be placed in rows [0, 1, 2, 3, 4, 5]
                coords = [
                    (row_start + i, col) for i in range(3)
                ]  # iterate three times to place 3 pixels
                configs.append(SpatialConfig(primary=coords, secondary=[], y=1))

    elif pattern == CNNPattern.DIAGONAL:
        # Both limited to 6, as we have diagonals of three, so starting pixels can never be beyond row/col 5
        for row_start in range(6):
            for col_start in range(6):
                configs.append(
                    SpatialConfig(
                        primary=_diagonal_line(3, 0, row_start, col_start),
                        secondary=[],
                        y=0,
                    )
                )
                configs.append(
                    SpatialConfig(
                        primary=_diagonal_line(3, 1, row_start, col_start),
                        secondary=[],
                        y=1,
                    )
                )

    elif pattern == CNNPattern.PARALLEL_DIAGONAL:
        gap = 1

        for long_dir in range(2):
            for y in range(2):
                short_dir = long_dir if y == 0 else 1 - long_dir

                # Place the diagonal of 3 (long diagonal)
                for long_row in range(6):
                    for long_col in range(6):
                        long_coords = _diagonal_line(3, long_dir, long_row, long_col)

                        # Calculate the bounding box
                        # For both directions, the diagonal spans a 3x3 box
                        # So when we reason from the top left corner, the box extends two to the right (max_row) and two down (max_col)
                        min_row, max_row = long_row - gap, long_row + 2 + gap
                        min_col, max_col = long_col - gap, long_col + 2 + gap

                        # Place the diagonal of 2 (short diagonal)
                        for row in range(7):
                            for col in range(7):
                                # Is short diagonal within the bounding box?
                                row_overlap = row <= max_row and row + 1 >= min_row
                                col_overlap = col <= max_col and col + 1 >= min_col

                                if not (row_overlap and col_overlap):
                                    short_coords = _diagonal_line(
                                        2, short_dir, row, col
                                    )

                                    configs.append(
                                        SpatialConfig(
                                            primary=long_coords,
                                            secondary=short_coords,
                                            y=y,
                                        )
                                    )

    return configs


def generate_from_config_pool(
    config_pool: list[SpatialConfig],
    num_samples: int,
    save_path: str | Path,
    noise_seed: int,
    noise_std: float = 0.15,
    brightness: float = 3.0,
    distraction: bool = False,
) -> list[RawCNNSample]:
    """Generate samples by going through the config_pool, adding noise and distraction pixels"""
    samples = []

    rng = np.random.default_rng(noise_seed)
    indices = rng.choice(
        len(config_pool), size=num_samples, replace=num_samples > len(config_pool)
    )

    for i, cfg_idx in enumerate(indices):
        primary_coords, secondary_coords, y = config_pool[cfg_idx]
        all_coords = primary_coords + secondary_coords

        g = torch.Generator().manual_seed(noise_seed + i)
        x = torch.randn(8, 8, generator=g)

        for r, c in primary_coords:
            x[r, c] += brightness

        for r, c in secondary_coords:
            x[r, c] += brightness * 1.5

        if distraction:
            candidates = [
                (r, c)
                for r in range(8)
                for c in range(8)
                if not any(max(abs(r - pr), abs(c - pc)) <= 1 for pr, pc in all_coords)
            ]

            num_d = int(torch.randint(1, 9, (1,), generator=g).item())

            if candidates:
                perm = torch.randperm(len(candidates), generator=g)
                for j in range(min(num_d, len(candidates))):
                    dr, dc = candidates[perm[j].item()]
                    x[dr, dc] += brightness / 1.5

        x += torch.randn(x.size(), generator=g) * noise_std
        x_norm = (x - x.min()) / (x.max() - x.min())
        samples.append((x_norm.flatten(), y, Label.SPATIAL))

    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(samples, output_path)
    return samples


def generate_cnn_dataset(
    save_path: str | Path,
    n: int | None = None,
    noise_std: float = 0.15,
    seed: int = 42,
    brightness: float = 3.0,
    pattern: CNNPattern = CNNPattern.PARALLEL_DIAGONAL,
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
        pattern=CNNPattern.DIAGONAL,
        line_length=3,
    )
