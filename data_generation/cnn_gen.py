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

    CORNER = ("corner", False, False)
    SMILEY = ("smiley", False, False)
    PARALLEL_DIAGONAL = ("parallel_diagonal", False, False)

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

    def _apply_missing_logic(
        self,
        coords: list[tuple[int, int]],
        generator: torch.Generator,
    ) -> list[tuple[int, int]]:
        """Helper to randomly cut out middle pixel(s) of a line.
        50% probability to drop each middle pixel.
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
        """Helper to shift middle pixel(s)"""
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

        if self.pattern.allow_randomized:
            full_coords = self._apply_randomized_logic(full_coords, generator, y)

        final_coords = self._apply_missing_logic(full_coords, generator)

        return final_coords, y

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

        if self.pattern.allow_randomized:
            full_coords = self._apply_randomized_logic(full_coords, generator, y)

        final_coords = self._apply_missing_logic(full_coords, generator)
        return final_coords, y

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
        long_r = torch.randint(0, 5, (1,), generator=generator).item()
        long_c = torch.randint(0, 5, (1,), generator=generator).item()
        long_coords = get_line(3, long_dir, long_r, long_c)

        long_rows = [r for r, c in long_coords]
        long_cols = [c for r, c in long_coords]

        # Create forbidden zone, just the main diagonal with a gap of one
        min_r, max_r = min(long_rows) - 1, max(long_rows) + 1
        min_c, max_c = min(long_cols) - 1, max(long_cols) + 1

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
        if self.pattern.type == "hv":
            coords, y = self._get_hv_lines(generator)
            for r, c in coords:
                x[r, c] += self.brightness

        elif self.pattern.type == "diagonal":
            coords, y = self._get_diagonal(generator)
            for r, c in coords:
                x[r, c] += self.brightness

        elif self.pattern.type == "smiley":
            eye_coords, mouth_coords, y = self._get_smiley(generator)
            coords = eye_coords + mouth_coords

            for r, c in eye_coords:
                x[r, c] += self.brightness * 1.5

            for r, c in mouth_coords:
                x[r, c] += self.brightness
        elif self.pattern.type == "parallel_diagonal":
            long_coords, short_coords, y = self._get_parallel_diagonal(generator)
            coords = long_coords + short_coords

            for r, c in long_coords:
                x[r, c] += self.brightness

            # Boost short coords to make it stand out for the cnn
            # (so the cnn can distinguish easier between the two)
            # Saves some trouble
            for r, c in short_coords:
                x[r, c] += self.brightness * 1.5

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
