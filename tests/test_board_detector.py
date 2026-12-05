import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PySide6.QtMultimedia import QCameraDevice

from src.chess_camera.board_detector import BoardDetector, StableBoardTracker
from src.chess_camera.camera_app import (
    _is_external_camera,
    _resolve_camera_index,
    _snapshot_board_detection,
)
from src.chess_camera.diagnostics import (
    DiagnosticStore,
    RawCameraCaptureService,
)


def _perspective_board() -> tuple[np.ndarray, np.ndarray]:
    square_size = 80
    board_size = square_size * 8
    board = np.zeros((board_size, board_size, 3), dtype=np.uint8)
    for row in range(8):
        for column in range(8):
            color = 225 if (row + column) % 2 else 25
            top_left = (column * square_size, row * square_size)
            bottom_right = (
                (column + 1) * square_size,
                (row + 1) * square_size,
            )
            cv2.rectangle(board, top_left, bottom_right, (color,) * 3, -1)

    source_corners = np.array(
        [[0, 0], [board_size, 0], [board_size, board_size], [0, board_size]],
        dtype=np.float32,
    )
    destination_corners = np.array(
        [[310, 95], [1010, 145], [920, 650], [225, 590]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(source_corners, destination_corners)
    image = cv2.warpPerspective(
        board,
        transform,
        (1280, 720),
        borderValue=(140, 140, 140),
    )
    return image, destination_corners


def _perspective_board_with_starting_pieces() -> tuple[np.ndarray, np.ndarray]:
    square_size = 80
    board_size = square_size * 8
    board = np.zeros((board_size, board_size, 3), dtype=np.uint8)
    for row in range(8):
        for column in range(8):
            color = 225 if (row + column) % 2 else 25
            cv2.rectangle(
                board,
                (column * square_size, row * square_size),
                ((column + 1) * square_size, (row + 1) * square_size),
                (color,) * 3,
                -1,
            )
    for row in (0, 1, 6, 7):
        piece_color = 55 if row < 2 else 205
        outline_color = 210 if row < 2 else 45
        for column in range(8):
            center = (
                round((column + 0.5) * square_size),
                round((row + 0.5) * square_size),
            )
            cv2.circle(board, center, 25, (outline_color,) * 3, -1)
            cv2.circle(board, center, 21, (piece_color,) * 3, -1)

    source_corners = np.asarray(
        [[0, 0], [board_size, 0], [board_size, board_size], [0, board_size]],
        dtype=np.float32,
    )
    destination_corners = np.asarray(
        [[310, 95], [1010, 145], [920, 650], [225, 590]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(source_corners, destination_corners)
    image = cv2.warpPerspective(
        board,
        transform,
        (1280, 720),
        borderValue=(140, 140, 140),
    )
    return image, destination_corners


def _place_board(
    image: np.ndarray,
    destination_corners: np.ndarray,
) -> None:
    square_size = 80
    board_size = square_size * 8
    board = np.zeros((board_size, board_size, 3), dtype=np.uint8)
    for row in range(8):
        for column in range(8):
            color = 225 if (row + column) % 2 else 25
            cv2.rectangle(
                board,
                (column * square_size, row * square_size),
                ((column + 1) * square_size, (row + 1) * square_size),
                (color,) * 3,
                -1,
            )

    source_corners = np.array(
        [[0, 0], [board_size, 0], [board_size, board_size], [0, board_size]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(source_corners, destination_corners)
    warped_board = cv2.warpPerspective(
        board,
        transform,
        (image.shape[1], image.shape[0]),
    )
    mask = cv2.warpPerspective(
        np.full((board_size, board_size), 255, dtype=np.uint8),
        transform,
        (image.shape[1], image.shape[0]),
    )
    image[mask > 0] = warped_board[mask > 0]


def test_detects_full_grid_from_inner_corners() -> None:
    image, expected_corners = _perspective_board()

    detection = BoardDetector().detect(image)

    assert detection is not None
    assert detection.grid_points.shape == (9, 9, 2)
    assert detection.confidence >= 0.8
    corner_error = np.linalg.norm(
        detection.outer_corners - expected_corners,
        axis=1,
    )
    assert float(np.max(corner_error)) < 8.0

    overlay = BoardDetector.draw_overlay(image, detection)

    assert overlay.shape == image.shape
    assert np.any(overlay != image)


def test_detects_board_below_former_relative_area_floor() -> None:
    image = np.full((720, 1280, 3), 140, dtype=np.uint8)
    expected_corners = np.asarray(
        [[550, 250], [720, 255], [715, 390], [545, 385]],
        dtype=np.float32,
    )
    _place_board(image, expected_corners)
    area_ratio = abs(float(cv2.contourArea(expected_corners))) / (
        image.shape[0] * image.shape[1]
    )
    assert area_ratio < 0.04

    detection = BoardDetector().detect(image)

    assert detection is not None
    corner_error = np.linalg.norm(
        detection.outer_corners - expected_corners,
        axis=1,
    )
    assert float(np.max(corner_error)) < 8.0


def test_returns_none_when_no_board_is_present() -> None:
    image = np.full((720, 1280, 3), 140, dtype=np.uint8)

    assert BoardDetector().detect(image) is None


def _board_with_covered_outer_bands(
    *,
    cover_top_rows: float,
    cover_bottom_rows: float,
) -> tuple[np.ndarray, np.ndarray]:
    board = np.full((800, 800, 3), (75, 100, 125), dtype=np.uint8)
    square = 80
    origin = 80
    for row in range(8):
        for column in range(8):
            color = (225, 225, 225) if (row + column) % 2 == 0 else (70, 70, 70)
            cv2.rectangle(
                board,
                (origin + column * square, origin + row * square),
                (origin + (column + 1) * square, origin + (row + 1) * square),
                color,
                -1,
            )
    if cover_top_rows > 0:
        cv2.rectangle(
            board,
            (origin, origin),
            (origin + 8 * square, origin + int(cover_top_rows * square)),
            (210, 210, 200),
            -1,
        )
    if cover_bottom_rows > 0:
        cv2.rectangle(
            board,
            (origin, origin + int((8 - cover_bottom_rows) * square)),
            (origin + 8 * square, origin + 8 * square),
            (35, 35, 35),
            -1,
        )
    frame = np.full((720, 1280, 3), 160, dtype=np.uint8)
    src = np.array([[0, 0], [800, 0], [800, 800], [0, 800]], dtype=np.float32)
    dst = np.array(
        [[360, 100], [920, 110], [950, 620], [330, 610]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(board, transform, (1280, 720))
    mask = cv2.warpPerspective(
        np.full((800, 800), 255, dtype=np.uint8),
        transform,
        (1280, 720),
    )
    frame[mask > 0] = warped[mask > 0]
    expected_outer = np.asarray(
        cv2.perspectiveTransform(
            np.array(
                [
                    [origin, origin],
                    [origin + 8 * square, origin],
                    [origin + 8 * square, origin + 8 * square],
                    [origin, origin + 8 * square],
                ],
                dtype=np.float32,
            ).reshape(-1, 1, 2),
            transform,
        ),
        dtype=np.float32,
    ).reshape(4, 2)
    return frame, expected_outer


def _min_outer_corner_error(
    detected: np.ndarray,
    expected: np.ndarray,
) -> float:
    errors = [
        float(np.max(np.linalg.norm(np.roll(detected, shift, axis=0) - expected, axis=1)))
        for shift in range(4)
    ]
    errors.extend(
        float(
            np.max(
                np.linalg.norm(
                    np.roll(detected[::-1], shift, axis=0) - expected,
                    axis=1,
                )
            )
        )
        for shift in range(4)
    )
    return min(errors)


def test_detects_board_from_visible_middle_when_outer_ranks_are_covered() -> None:
    image, expected_corners = _board_with_covered_outer_bands(
        cover_top_rows=1.3,
        cover_bottom_rows=1.3,
    )

    detection = BoardDetector().detect(image)

    assert detection is not None
    assert detection.method == "visible middle corners"
    assert _min_outer_corner_error(detection.outer_corners, expected_corners) < 4.0


def test_detects_board_from_shifted_visible_middle_band() -> None:
    image, expected_corners = _board_with_covered_outer_bands(
        cover_top_rows=0.0,
        cover_bottom_rows=2.3,
    )

    detection = BoardDetector().detect(image)

    assert detection is not None
    assert detection.method == "visible middle corners"
    assert _min_outer_corner_error(detection.outer_corners, expected_corners) < 4.0


def test_snapshot_uses_verified_grid_when_detection_is_inconclusive() -> None:
    image, _expected_corners = _perspective_board()
    calibrated = BoardDetector().detect(image)
    assert calibrated is not None
    remapped_grid = calibrated.grid_points + np.asarray(
        [12.0, -4.0],
        dtype=np.float32,
    )
    detector = SimpleNamespace(detect=lambda _frame: None)
    result = SimpleNamespace(
        board_detection=calibrated,
        mapping=SimpleNamespace(camera_grid=remapped_grid),
    )

    detection = _snapshot_board_detection(
        detector,
        np.zeros((100, 100, 3), dtype=np.uint8),
        result,
    )

    assert detection is not None
    assert detection.method == "verified calibrated camera grid"
    np.testing.assert_array_equal(detection.grid_points, remapped_grid)


def test_uses_alternating_color_fallback_when_corners_are_unavailable(
    monkeypatch,
) -> None:
    image, expected_corners = _perspective_board()
    detector = BoardDetector()
    monkeypatch.setattr(
        detector,
        "_find_inner_corners",
        lambda _gray: (False, None),
    )

    detection = detector.detect(image)

    assert detection is not None
    assert detection.method == "alternating-color quadrilateral"
    assert detection.reprojection_error is None
    corner_error = np.linalg.norm(
        detection.outer_corners - expected_corners,
        axis=1,
    )
    assert float(np.max(corner_error)) < 12.0


def test_corrects_one_square_shifted_raster_hypothesis() -> None:
    image, expected_corners = _perspective_board_with_starting_pieces()
    target_corners = np.asarray(
        [[0, 0], [511, 0], [511, 511], [0, 511]],
        dtype=np.float32,
    )
    inverse_transform = np.linalg.inv(
        cv2.getPerspectiveTransform(expected_corners, target_corners)
    ).astype(np.float32)
    shifted_model = np.asarray(
        [[-64, -64], [447, -64], [447, 447], [-64, 447]],
        dtype=np.float32,
    )
    shifted_corners = np.asarray(
        cv2.perspectiveTransform(
            shifted_model.reshape(-1, 1, 2),
            inverse_transform,
        ),
        dtype=np.float32,
    ).reshape(4, 2)

    corrected, _score, _separation, edge_consistency = (
        BoardDetector._best_grid_hypothesis(image, shifted_corners)
    )

    corner_error = np.linalg.norm(corrected - expected_corners, axis=1)
    assert float(np.max(corner_error)) < 2.0
    assert edge_consistency == 1.0


def test_detects_playing_surface_with_starting_pieces(
    monkeypatch,
) -> None:
    image, expected_corners = _perspective_board_with_starting_pieces()
    detector = BoardDetector()
    monkeypatch.setattr(
        detector,
        "_find_inner_corners",
        lambda _gray: (False, None),
    )

    detection = detector.detect(image)

    assert detection is not None
    corner_error = np.linalg.norm(
        detection.outer_corners - expected_corners,
        axis=1,
    )
    assert float(np.max(corner_error)) < 15.0


def test_rejects_visible_board_side_as_playing_surface(
    monkeypatch,
) -> None:
    image = np.full((720, 1280, 3), 140, dtype=np.uint8)
    top_corners = np.asarray(
        [[310, 95], [1010, 145], [920, 600], [225, 550]],
        dtype=np.float32,
    )
    visible_side = np.asarray(
        [
            top_corners[3],
            top_corners[2],
            top_corners[2] + np.asarray([-4, 55], dtype=np.float32),
            top_corners[3] + np.asarray([4, 55], dtype=np.float32),
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(image, visible_side, (70, 95, 120))
    _place_board(image, top_corners)
    detector = BoardDetector()
    monkeypatch.setattr(
        detector,
        "_find_inner_corners",
        lambda _gray: (False, None),
    )

    detection = detector.detect(image)

    assert detection is not None
    corner_error = np.linalg.norm(
        detection.outer_corners - top_corners,
        axis=1,
    )
    assert float(np.max(corner_error)) < 15.0


def test_grid_refinement_handles_invalid_sequential_spacing() -> None:
    rng = np.random.default_rng(2)
    frame = rng.integers(
        0,
        256,
        (512, 512, 3),
        dtype=np.uint8,
    )
    corners = np.asarray(
        [[0, 0], [511, 0], [511, 511], [0, 511]],
        dtype=np.float32,
    )

    refined, _alignment = BoardDetector._refine_grid_corners(
        frame,
        corners,
    )

    assert refined.shape == (4, 2)
    assert np.all(np.isfinite(refined))


def test_tracker_freezes_through_motion_and_confirms_stable_move() -> None:
    image, _expected_corners = _perspective_board()
    initial = BoardDetector().detect(image)
    assert initial is not None
    moved = replace(
        initial,
        grid_points=(
            initial.grid_points
            + np.asarray([12, 4], dtype=np.float32)
        ),
    )

    class SequenceDetector:
        def __init__(self) -> None:
            self.results = [moved, moved, moved, moved]

        def detect(self, _frame: np.ndarray):
            return self.results.pop(0)

    tracker = StableBoardTracker(SequenceDetector(), stable_frame_count=3)
    tracker.reset(initial)
    stable_frame = np.zeros_like(image)
    moving_frame = stable_frame.copy()
    moving_frame[150:600, 300:950] = 255

    assert tracker.detect(stable_frame) is initial
    assert tracker.detect(moving_frame) is initial
    assert tracker.state == "motion_or_occlusion"
    assert tracker.detect(stable_frame) is initial
    assert tracker.state == "motion_or_occlusion"
    assert tracker.detect(stable_frame) is initial
    assert tracker.detect(stable_frame) is initial
    confirmed = tracker.detect(stable_frame)

    assert confirmed is moved
    assert tracker.state == "stable_board"


def test_tracker_ignores_reflected_grid_order_for_stationary_board() -> None:
    image, _expected_corners = _perspective_board()
    initial = BoardDetector().detect(image)
    assert initial is not None
    reflected_detection = replace(
        initial,
        grid_points=np.flip(initial.grid_points, axis=1).copy(),
    )

    class ReflectedDetector:
        @staticmethod
        def detect(_frame: np.ndarray):
            return reflected_detection

    tracker = StableBoardTracker(ReflectedDetector(), stable_frame_count=3)
    tracker.reset(initial)
    frame = np.zeros_like(image)

    for _index in range(4):
        assert tracker.detect(frame) is initial
        assert tracker.state == "stable_board"


def test_tracker_keeps_confirmed_board_when_detection_is_occluded() -> None:
    image, _expected_corners = _perspective_board()
    initial = BoardDetector().detect(image)
    assert initial is not None

    class MissingDetector:
        @staticmethod
        def detect(_frame: np.ndarray):
            return None

    tracker = StableBoardTracker(MissingDetector())
    tracker.reset(initial)
    frame = np.zeros_like(image)

    assert tracker.detect(frame) is initial
    assert tracker.state == "motion_or_occlusion"


def test_selects_board_closest_to_image_center() -> None:
    image = np.full((900, 1600, 3), 140, dtype=np.uint8)
    off_center_board = np.array(
        [[40, 130], [530, 100], [570, 650], [25, 680]],
        dtype=np.float32,
    )
    centered_board = np.array(
        [[610, 230], [1160, 210], [1190, 730], [590, 710]],
        dtype=np.float32,
    )
    _place_board(image, off_center_board)
    _place_board(image, centered_board)

    detection = BoardDetector().detect(image)

    assert detection is not None
    expected_center = centered_board.mean(axis=0)
    detected_center = detection.grid_points[4, 4]
    assert float(np.linalg.norm(detected_center - expected_center)) < 20.0


def test_resolves_saved_camera_before_default() -> None:
    assert (
        _resolve_camera_index(
            ["Logitech Webcam", "Integrated Webcam"],
            ["logitech-id", "integrated-id"],
            saved_key="logitech-id",
            selector=None,
        )
        == 0
    )


def test_resolves_camera_by_unique_name_fragment() -> None:
    assert (
        _resolve_camera_index(
            ["Logitech Webcam", "Integrated Webcam"],
            ["logitech-id", "integrated-id"],
            saved_key="",
            selector="logitech",
        )
        == 0
    )


def test_missing_saved_camera_does_not_select_available_replacement() -> None:
    assert (
        _resolve_camera_index(
            ["Other Camera"],
            ["other-id"],
            saved_key="remembered-id",
            selector=None,
        )
        is None
    )


def test_external_camera_filter_rejects_integrated_devices() -> None:
    unspecified = QCameraDevice.Position.UnspecifiedPosition

    assert _is_external_camera("Logitech Webcam C930e", unspecified)
    assert not _is_external_camera("Integrated Webcam", unspecified)
    assert not _is_external_camera(
        "Laptop Camera",
        QCameraDevice.Position.FrontFace,
    )


def test_saves_diagnostics_and_enforces_retention(tmp_path: Path) -> None:
    image, _ = _perspective_board()
    detection = BoardDetector().detect(image)
    assert detection is not None
    overlay = BoardDetector.draw_overlay(image, detection)
    store = DiagnosticStore(tmp_path, max_captures=2)

    first_capture = store.save(
        image,
        overlay,
        detection,
        camera_name="Test Camera",
        camera_id="test-id",
    )
    store.save(image, None, None, "Test Camera", "test-id")
    latest_capture = store.save(
        image,
        overlay,
        detection,
        camera_name="Test Camera",
        camera_id="test-id",
    )

    assert not first_capture.exists()
    assert len(list(tmp_path.iterdir())) == 2
    assert (latest_capture / "original.png").is_file()
    assert (latest_capture / "overlay.png").is_file()
    metadata = json.loads(
        (latest_capture / "detection.json").read_text(encoding="utf-8")
    )
    assert metadata["camera"]["name"] == "Test Camera"
    assert metadata["detection"]["success"] is True
    assert metadata["detection"]["method"] == detection.method
    assert len(metadata["detection"]["grid_points"]) == 9


def test_raw_camera_capture_saves_an_unchanged_frame(tmp_path: Path) -> None:
    frame, _ = _perspective_board()
    original = frame.copy()
    service = RawCameraCaptureService(DiagnosticStore(tmp_path))

    capture = service.capture(
        frame,
        camera_name="Test Camera",
        camera_id="test-id",
    )

    saved = cv2.imread(str(capture / "original.png"))
    assert saved is not None
    assert np.array_equal(saved, original)
    metadata = json.loads(
        (capture / "detection.json").read_text(encoding="utf-8")
    )
    assert metadata["camera"] == {
        "name": "Test Camera",
        "id": "test-id",
    }
    assert metadata["detection"] == {"success": False}
