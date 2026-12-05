import cv2
import numpy as np

from src.chess_camera.occupancy import (
    detect_starting_position_orientation,
    extract_square_regions,
    rectify_board,
)


def _camera_grid(size: int = 800) -> np.ndarray:
    coordinates = np.linspace(0, size - 1, 9, dtype=np.float32)
    x_grid, y_grid = np.meshgrid(coordinates, coordinates)
    return np.stack((x_grid, y_grid), axis=2)


def _starting_position() -> np.ndarray:
    image = np.zeros((800, 800, 3), dtype=np.uint8)
    for row in range(8):
        for column in range(8):
            image[
                row * 100 : (row + 1) * 100,
                column * 100 : (column + 1) * 100,
            ] = (
                (190, 210, 225)
                if (row + column) % 2 == 0
                else (65, 90, 120)
            )
            if row not in (0, 1, 6, 7):
                continue
            piece_color = (
                (225, 225, 225) if row >= 6 else (25, 25, 25)
            )
            center = (column * 100 + 50, row * 100 + 50)
            cv2.circle(image, center, 28, piece_color, -1, cv2.LINE_AA)
            cv2.circle(
                image,
                (center[0], center[1] - 10),
                17,
                tuple(min(value + 20, 255) for value in piece_color),
                -1,
                cv2.LINE_AA,
            )
    return image


def test_rectifies_and_extracts_all_square_interiors() -> None:
    canonical = rectify_board(_starting_position(), _camera_grid())
    regions = extract_square_regions(canonical)

    assert canonical.shape == (800, 800, 3)
    assert len(regions) == 8
    assert all(len(row) == 8 for row in regions)
    assert all(
        region.shape == (70, 70, 3)
        for row in regions
        for region in row
    )


def test_piece_colors_put_white_starting_side_at_ui_bottom() -> None:
    starting = _starting_position()
    occupied = frozenset(
        (row, column)
        for row in (0, 1, 6, 7)
        for column in range(8)
    )

    assert detect_starting_position_orientation(
        starting, _camera_grid(), occupied, 0
    ) == 0
    assert detect_starting_position_orientation(
        cv2.rotate(starting, cv2.ROTATE_180),
        _camera_grid(),
        occupied,
        0,
    ) == 2


def test_piece_color_orientation_allows_small_starting_side_gaps() -> None:
    occupied = {
        (row, column)
        for row in (0, 1, 6, 7)
        for column in range(8)
    }
    occupied.difference_update({(0, 0), (1, 1), (6, 6), (7, 7)})
    occupied.update({(3, 3), (4, 4)})

    assert detect_starting_position_orientation(
        cv2.rotate(_starting_position(), cv2.ROTATE_180),
        _camera_grid(),
        frozenset(occupied),
        0,
    ) == 2


def test_piece_color_orientation_requires_evidence_on_both_sides() -> None:
    with np.testing.assert_raises_regex(
        ValueError,
        "at least eight occupied squares",
    ):
        detect_starting_position_orientation(
            _starting_position(),
            _camera_grid(),
            frozenset({(0, 0)}),
            0,
        )
