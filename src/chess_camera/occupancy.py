from dataclasses import dataclass, field
from typing import Literal, TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray

from .board_detector import FloatArray, ImageArray

OccupancyLabel = Literal["empty", "occupied", "unknown"]
ObservedPieceColour = Literal["white", "black"]
OccupancyGrid: TypeAlias = NDArray[np.str_]


@dataclass(frozen=True)
class OccupancyResult:
    labels: OccupancyGrid
    scores: FloatArray
    piece_colours: dict[tuple[int, int], ObservedPieceColour] = field(default_factory=dict)

    @property
    def occupied_squares(self) -> frozenset[tuple[int, int]]:
        return frozenset(
            (row, column)
            for row in range(8)
            for column in range(8)
            if self.labels[row, column] == "occupied"
        )

    @property
    def occupied_count(self) -> int:
        return int(np.count_nonzero(self.labels == "occupied"))

    @property
    def empty_count(self) -> int:
        return int(np.count_nonzero(self.labels == "empty"))

    @property
    def unknown_count(self) -> int:
        return int(np.count_nonzero(self.labels == "unknown"))


@dataclass(frozen=True)
class OccupancyUpdate:
    state: Literal["stabilizing", "settling", "stable", "motion"]
    observation_count: int
    required_observations: int
    result: OccupancyResult | None


def rectify_board(
    frame: ImageArray,
    camera_grid: FloatArray,
    size: int = 800,
) -> ImageArray:
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Occupancy detection requires a BGR camera frame.")
    if camera_grid.shape != (9, 9, 2):
        raise ValueError("Camera grid must have shape (9, 9, 2).")
    if size < 8 or size % 8 != 0:
        raise ValueError("Rectified board size must be divisible by eight.")
    source = np.asarray(
        camera_grid[[0, 0, 8, 8], [0, 8, 8, 0]],
        dtype=np.float32,
    )
    destination = np.asarray(
        [
            [0, 0],
            [size - 1, 0],
            [size - 1, size - 1],
            [0, size - 1],
        ],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(source, destination)
    return np.asarray(
        cv2.warpPerspective(frame, transform, (size, size)),
        dtype=np.uint8,
    )


def extract_square_regions(
    canonical: ImageArray,
    *,
    margin_fraction: float = 0.15,
) -> list[list[ImageArray]]:
    if canonical.ndim != 3 or canonical.shape[2] != 3:
        raise ValueError("Canonical board must be a BGR image.")
    height, width = canonical.shape[:2]
    if height != width or width % 8 != 0:
        raise ValueError(
            "Canonical board must be square and divisible by eight."
        )
    if not 0 <= margin_fraction < 0.4:
        raise ValueError("Square margin must be between 0% and 40%.")
    square_size = width // 8
    margin = round(square_size * margin_fraction)
    return [
        [
            canonical[
                row * square_size + margin : (row + 1) * square_size - margin,
                column * square_size
                + margin : (column + 1) * square_size
                - margin,
            ]
            for column in range(8)
        ]
        for row in range(8)
    ]


def detect_starting_position_orientation(
    frame: ImageArray,
    camera_grid: FloatArray,
    occupied_squares: frozenset[tuple[int, int]],
    parity_turns: int,
    *,
    minimum_piece_contrast: float = 15.0,
) -> int:
    if parity_turns not in (0, 1, 2, 3):
        raise ValueError("Board orientation must be a quarter-turn count.")
    if minimum_piece_contrast <= 0:
        raise ValueError("Minimum piece contrast must be positive.")
    candidate = parity_turns % 2
    candidate_side = frozenset(
        _rotate_square(row, column, candidate)
        for row in (0, 1)
        for column in range(8)
    )
    opposite_side = frozenset(
        _rotate_square(row, column, candidate)
        for row in (6, 7)
        for column in range(8)
    )
    if (
        len(occupied_squares & candidate_side) < 8
        or len(occupied_squares & opposite_side) < 8
    ):
        raise ValueError(
            "White-side orientation requires at least eight occupied squares "
            "on each starting side."
        )

    regions = extract_square_regions(rectify_board(frame, camera_grid))

    def side_luminance(
        turns: int,
        ui_rows: tuple[int, int],
    ) -> float:
        values: list[float] = []
        for ui_row in ui_rows:
            for ui_column in range(8):
                row, column = _rotate_square(
                    ui_row,
                    ui_column,
                    turns,
                )
                if (row, column) not in occupied_squares:
                    continue
                lab = cv2.cvtColor(
                    regions[row][column],
                    cv2.COLOR_BGR2LAB,
                )
                height, width = lab.shape[:2]
                center = lab[
                    height // 4 : 3 * height // 4,
                    width // 4 : 3 * width // 4,
                    0,
                ]
                values.append(float(np.median(center)))
        return float(np.median(values))

    opposite = (candidate + 2) % 4
    contrast = (
        side_luminance(candidate, (6, 7))
        - side_luminance(candidate, (0, 1))
    )
    if abs(contrast) < minimum_piece_contrast:
        raise ValueError(
            "White and black starting sides do not have enough contrast."
        )
    return candidate if contrast > 0 else opposite


def _rotate_square(
    row: int,
    column: int,
    quarter_turns: int,
) -> tuple[int, int]:
    for _index in range(quarter_turns % 4):
        row, column = column, 7 - row
    return row, column
