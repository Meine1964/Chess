from collections.abc import Iterator, Mapping
from dataclasses import replace

import cv2
import numpy as np
from numpy.typing import NDArray

from .board_detector import BoardDetection, FloatArray, ImageArray
from .projector_calibration import (
    Axis,
    CalibrationError,
    GrayImage,
    MappingResult,
    ValidationResult,
    board_mask,
    fit_projector_mapping,
    locate_validation_target,
    require_board_plane_support,
    select_board_plane_support,
    validation_result,
)

PhaseKey = tuple[Axis, int, int]
_AXES: tuple[Axis, Axis] = ("x", "y")
_FINE_CYCLES = 4
_COARSE_START = 0.125
_COARSE_SPAN = 0.75
_MINIMUM_MODULATION = 8.0
_MAXIMUM_COARSE_ERROR = 0.06
RIM_MARKER_RGB = (255, 0, 255)
_RIM_RADIUS = 0.045
_RIM_INSET = 0.10
_RIM_ORDINATES = (1.25, 4.0, 6.75)
_RIM_POINTS = np.asarray(
    [(t, -_RIM_INSET) for t in _RIM_ORDINATES]
    + [(8 + _RIM_INSET, t) for t in _RIM_ORDINATES]
    + [(t, 8 + _RIM_INSET) for t in _RIM_ORDINATES]
    + [(-_RIM_INSET, t) for t in _RIM_ORDINATES],
    dtype=np.float32,
)
_CHECK_MARKERS = np.arange(12) % 3 == 1
_Y, _X = np.mgrid[:9, :9]
_BOARD_GRID = np.stack((_X, _Y), axis=-1).astype(np.float32)


def _transform(points: FloatArray, homography: FloatArray) -> FloatArray:
    return np.asarray(
        cv2.perspectiveTransform(points.reshape(-1, 1, 2), homography),
        dtype=np.float32,
    ).reshape(points.shape)


def _board_homography(grid: FloatArray) -> FloatArray:
    transform, _ = cv2.findHomography(
        _BOARD_GRID.reshape(-1, 2), grid.reshape(-1, 2)
    )
    if transform is None or not np.all(np.isfinite(transform)):
        raise CalibrationError("The board grid is degenerate.")
    return np.asarray(transform, dtype=np.float32)


def rim_marker_polygons(grid: FloatArray) -> tuple[FloatArray, ...]:
    angles = np.arange(16) * (2 * np.pi / 16)
    circle = _RIM_RADIUS * np.column_stack((np.cos(angles), np.sin(angles)))
    points = (_RIM_POINTS[:, None, :] + circle).astype(np.float32)
    return tuple(_transform(points, _board_homography(grid)))


def square_width(grid: FloatArray) -> float:
    return float(min(
        np.median(np.linalg.norm(np.diff(grid, axis=1), axis=2)),
        np.median(np.linalg.norm(np.diff(grid, axis=0), axis=2)),
    ))


_TARGET_SQUARES = (
    ((2, 0), (3, 2)), ((2, 7), (3, 5)),
    ((5, 7), (4, 5)), ((5, 0), (4, 2)),
)
AcquisitionTargets = tuple[FloatArray, ...]


def select_acquisition_targets(
    black: GrayImage, grid: FloatArray, occupied: frozenset[tuple[int, int]],
    previous: AcquisitionTargets = (),
) -> AcquisitionTargets:
    rectified = cv2.warpPerspective(
        black, np.diag([12.0, 12.0, 1.0]) @ np.linalg.inv(_board_homography(grid)),
        (96, 96),
    )
    patches = rectified.reshape(8, 12, 8, 12).transpose(0, 2, 1, 3)
    centers = patches[..., 3:9, 3:9]
    border = np.concatenate((
        patches[..., 2, 3:9], patches[..., 9, 3:9],
        patches[..., 3:9, 2], patches[..., 3:9, 9],
    ), axis=-1)
    low, high = np.percentile(centers, (10, 90), axis=(-2, -1))
    clear = (high - low <= 22) & (
        np.abs(np.median(centers, axis=(-2, -1)) - np.median(border, axis=-1)) <= 18
    )
    for row, col in occupied:
        clear[row, col] = False

    layout = []
    for index, preferred in enumerate(_TARGET_SQUARES):
        row_start, col_start = (4 * (axis // 4) for axis in preferred[0])
        available = {
            (row, col)
            for row in range(row_start, row_start + 4)
            for col in range(col_start, col_start + 4) if clear[row, col]
        }
        if not available:
            raise CalibrationError(f"No clear validation square in quadrant {index + 1}.")
        if previous:
            unused = available - {(int(y), int(x)) for x, y in previous[index]}
            if unused:
                available = unused
        chosen = []
        for row, col in preferred:
            if not available:
                break
            nearest = min(available, key=lambda sq: (
                (sq[0] - row) ** 2 + (sq[1] - col) ** 2, sq,
            ))
            available.remove(nearest)
            chosen.append((nearest[1] + 0.5, nearest[0] + 0.5))
        layout.append(np.asarray(chosen, dtype=np.float32))
    return tuple(layout)


def acquisition_check_pattern(
    grid: FloatArray, size: tuple[int, int], targets: AcquisitionTargets,
) -> GrayImage:
    width, height = size
    pattern = np.zeros((height, width), dtype=np.uint8)
    centers = _transform(np.concatenate(targets), _board_homography(grid))
    radius = max(2, round(0.13 * square_width(grid)))
    for x, y in centers.reshape(-1, 2):
        cv2.circle(pattern, (round(float(x)), round(float(y))), radius, 255, -1, cv2.LINE_AA)
    return pattern


class AcquisitionTargetsMissing(CalibrationError):
    """The check has no observed target in at least one quadrant."""


def measure_acquisition_targets(
    black: GrayImage, illuminated: GrayImage, grid: FloatArray, layout: AcquisitionTargets,
) -> ValidationResult:
    transform = _board_homography(grid)
    targets, measured, scales = [], [], []
    for quadrant, squares in enumerate(layout, 1):
        points = _transform(squares, transform)
        local_widths = np.minimum(
            np.linalg.norm(_transform(squares + (1, 0), transform) - points, axis=-1),
            np.linalg.norm(_transform(squares + (0, 1), transform) - points, axis=-1),
        )
        count = len(measured)
        for point, width in zip(points, local_widths, strict=True):
            try:
                observed = locate_validation_target(
                    black, illuminated, point, max(3, round(0.36 * float(width))),
                )
            except CalibrationError:
                continue
            targets.append(point)
            measured.append(observed)
            scales.append(width)
        if len(measured) == count:
            raise AcquisitionTargetsMissing(
                f"No projected validation target was found in quadrant {quadrant}."
            )
    return validation_result(
        np.asarray(measured, dtype=np.float32), np.asarray(targets, dtype=np.float32),
        np.asarray(scales, dtype=np.float32),
    )


class RimMarkersMissing(CalibrationError):
    """The steady markers do not supply a complete observation."""


def measure_rim_alignment(
    frame: ImageArray,
    detection: BoardDetection,
    rendered: MappingResult,
    projector_size: tuple[int, int],
) -> tuple[MappingResult, ValidationResult]:
    """Measure registered steady markers; reserve the middle of each edge."""
    board_to_camera = _board_homography(detection.grid_points)
    expected = _transform(_RIM_POINTS, board_to_camera)
    marker_output = _transform(
        _RIM_POINTS, _board_homography(rendered.projector_grid)
    )
    local_widths = np.minimum(
        np.linalg.norm(
            _transform(_RIM_POINTS + np.asarray([1, 0], dtype=np.float32), board_to_camera)
            - expected,
            axis=1,
        ),
        np.linalg.norm(
            _transform(_RIM_POINTS + np.asarray([0, 1], dtype=np.float32), board_to_camera)
            - expected,
            axis=1,
        ),
    ).astype(np.float32)
    measured = np.asarray([
        _find_rim_marker(frame, point, float(width))
        for point, width in zip(expected, local_widths, strict=True)
    ], dtype=np.float32)
    if not np.all(np.isfinite(measured)):
        raise RimMarkersMissing("Not all four rim edges have clear marker evidence.")

    camera_to_board = np.linalg.inv(board_to_camera)
    observed_board = _transform(measured, camera_to_board)
    outside = np.column_stack((
        -observed_board[:3, 1],
        observed_board[3:6, 0] - 8,
        observed_board[6:9, 1] - 8,
        -observed_board[9:, 0],
    ))
    if np.any(outside < 0.025) or np.any(outside > 0.175):
        raise CalibrationError("Projected markers have left the board rim.")

    fit = ~_CHECK_MARKERS
    homography, _ = cv2.findHomography(measured[fit], marker_output[fit])
    if homography is None or not np.all(np.isfinite(homography)):
        raise CalibrationError("Rim correspondences could not be fitted.")
    new_transform = np.asarray(homography, dtype=np.float32)
    projected = _transform(measured, new_transform)
    residual = np.linalg.norm(projected[fit] - marker_output[fit], axis=1)
    inverse = np.linalg.inv(new_transform)
    validation = validation_result(
        measured[_CHECK_MARKERS],
        _transform(marker_output[_CHECK_MARKERS], inverse),
        local_widths[_CHECK_MARKERS],
    )
    fit_error = np.linalg.norm(
        _transform(marker_output[fit], inverse) - measured[fit], axis=1
    ) / local_widths[fit]
    if validation.maximum_square_fraction >= 0.10 or np.max(fit_error) >= 0.10:
        raise CalibrationError("Rim alignment exceeds 10% of a square.")
    grid = _transform(detection.grid_points, new_transform)
    width, height = projector_size
    if (
        np.any(grid < 0)
        or np.any(grid[..., 0] >= width)
        or np.any(grid[..., 1] >= height)
    ):
        raise CalibrationError("The measured board extends outside the projector.")
    return replace(
        rendered,
        camera_grid=detection.grid_points.copy(),
        projector_grid=grid,
        camera_to_projector_homography=new_transform,
        rms_error=float(np.sqrt(np.mean(np.square(residual)))),
        maximum_error=float(np.max(residual)),
    ), validation


def _find_rim_marker(
    frame: ImageArray, point: FloatArray, width: float
) -> tuple[float, float]:
    x, y = (round(float(value)) for value in point)
    radius = max(3, round(0.42 * width))
    left, top = max(0, x - radius), max(0, y - radius)
    right = min(frame.shape[1], x + radius + 1)
    bottom = min(frame.shape[0], y + radius + 1)
    missing = (float("nan"), float("nan"))
    if right <= left or bottom <= top:
        return missing
    bgr = frame[top:bottom, left:right].astype(np.int16)
    chroma = np.minimum(bgr[..., 0], bgr[..., 2]) - bgr[..., 1]
    count, _, stats, centroids = cv2.connectedComponentsWithStats(
        (chroma >= 24).astype(np.uint8)
    )
    area = np.pi * (_RIM_RADIUS * width) ** 2
    matches = [
        index for index in range(1, count)
        if max(2, area * 0.25) <= stats[index, cv2.CC_STAT_AREA] <= max(6, area * 3)
        and np.linalg.norm(centroids[index] + (left - x, top - y)) < radius
    ]
    if len(matches) != 1:
        return missing
    cx, cy = centroids[matches[0]]
    return float(cx + left), float(cy + top)


def acquisition_patterns(
    projector_size: tuple[int, int],
) -> Iterator[tuple[PhaseKey, GrayImage]]:
    """Yield absolute-position patterns in capture order, without a seed."""
    width, height = projector_size
    if width < 2 or height < 2:
        raise ValueError("Phase patterns require both dimensions to exceed one.")
    for axis, length in zip(_AXES, projector_size, strict=True):
        position = np.arange(length, dtype=np.float32) / length
        for cycles in (1, _FINE_CYCLES):
            phase = (
                _COARSE_START + _COARSE_SPAN * position
                if cycles == 1
                else cycles * position
            )
            for step in range(4):
                line = np.rint(
                    127.5 + 127.5 * np.cos(2 * np.pi * phase + step * np.pi / 2)
                ).astype(np.uint8)
                vector = line[None, :] if axis == "x" else line[:, None]
                yield (axis, cycles, step), np.broadcast_to(
                    vector, (height, width)
                ).copy()


def fit_acquisition_candidate(
    detection: BoardDetection,
    captures: Mapping[PhaseKey, GrayImage],
    projector_size: tuple[int, int],
    *,
    empty_squares: NDArray[np.bool_] | None = None,
) -> MappingResult:
    """Fit a candidate only; the caller still needs live optical validation."""
    if min(projector_size) < 2:
        raise ValueError("Projector dimensions must exceed one.")
    keys = {
        (axis, cycles, step)
        for axis in _AXES
        for cycles in (1, _FINE_CYCLES)
        for step in range(4)
    }
    if captures.keys() != keys:
        raise ValueError("All sixteen phase captures are required.")
    shape = captures["x", 1, 0].shape
    if len(shape) != 2 or any(image.shape != shape for image in captures.values()):
        raise ValueError("Phase captures must be equally sized grayscale images.")

    board = board_mask(shape, detection)
    if not np.any(board):
        raise CalibrationError("The camera grid does not cover measurable pixels.")
    valid = board.copy()
    coordinates: list[NDArray[np.int32]] = []
    for axis, length in zip(_AXES, projector_size, strict=True):
        coarse_phase, coarse_valid = _decode_phase(captures, axis, 1)
        fine_phase, fine_valid = _decode_phase(captures, axis, _FINE_CYCLES)
        coarse_position = (coarse_phase - _COARSE_START) / _COARSE_SPAN
        # The absolute coarse ramp identifies the nearest fine period.
        position = (
            fine_phase + np.rint(_FINE_CYCLES * coarse_position - fine_phase)
        ) / _FINE_CYCLES
        valid &= (
            coarse_valid
            & fine_valid
            & (np.abs(position - coarse_position) <= _MAXIMUM_COARSE_ERROR)
            & (position >= -0.5 / length)
            & (position < 1 - 0.5 / length)
        )
        coordinates.append(np.rint(position * length).astype(np.int32))

    projector_x, projector_y = coordinates
    selection = select_board_plane_support(
        detection, projector_x, projector_y, valid, projector_size,
        empty_squares=empty_squares,
    )
    require_board_plane_support(selection)
    return fit_projector_mapping(
        detection, projector_x, projector_y, selection.mask, projector_size,
        float(np.count_nonzero(valid) / np.count_nonzero(board)),
        local_corrections=False,
    )


def _decode_phase(
    captures: Mapping[PhaseKey, GrayImage], axis: Axis, cycles: int
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    a, b, c, d = (
        captures[axis, cycles, step].astype(np.float32) for step in range(4)
    )
    sine = d - b
    cosine = a - c
    phase = np.mod(np.arctan2(sine, cosine) / (2 * np.pi), 1.0)
    return phase, np.hypot(sine, cosine) >= 2 * _MINIMUM_MODULATION
