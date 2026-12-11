import hashlib
import json
import random
import sqlite3
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QProcess, QSettings, Qt
from PySide6.QtGui import QContextMenuEvent, QTextCursor
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QMenu,
    QMessageBox,
    QPushButton,
    QWidget,
)

from src.chess_camera.board_recognition import (
    BoardProbabilities,
    BoardRecognitionDetector,
    BoardRecognitionModel,
    prepare_board_input,
)
from src.chess_camera.chessboard_widget import LICHESS_DARK, LICHESS_LIGHT, rotate_square
from src.chess_camera.obstruction_ai import (
    ObstructionAiModel,
    prepare_obstruction_input,
)
from src.chess_camera.projector import (
    PROJECTED_ILLEGAL_MOVE,
    PROJECTED_LEGAL_MOVE,
    ProjectorWindow,
)
from src.chess_camera import whole_board_tools
from src.chess_camera.whole_board_data import (
    CANONICAL_IMAGE_SIZE,
    WholeBoardDataset,
    board_region,
    canonical_board_image,
    fen_piece_placement,
    generated_training_position,
    parse_fen_piece_placement,
    STANDARD_EQUIPMENT_INVENTORY,
    STANDARD_PIECE_INVENTORY,
)
from src.chess_camera.whole_board_tools import (
    GeneratedPositionCollector,
    ImageExplorer,
    OccupationTest,
    WholeBoardVisionTools,
    _training_image,
)
from scripts.directml_training import ObstructionVisionNet, WholeBoardVisionNet
from scripts.train_board_recognition import (
    _partition_captures,
    board_loss,
    prepare_records,
    select_binary_threshold,
)
from scripts.train_obstruction_detector import select_safe_threshold


def camera_frame_and_grid():
    frame = np.zeros((640, 640, 3), np.uint8)
    frame[:, :, 0] = np.arange(640, dtype=np.uint16)[:, None] % 256
    frame[:, :, 1] = np.arange(640, dtype=np.uint16)[None, :] % 256
    grid = np.zeros((9, 9, 2), np.float32)
    grid[:, :, 0] = np.linspace(160, 480, 9)[None, :]
    grid[:, :, 1] = np.linspace(160, 480, 9)[:, None]
    return frame, grid


def checkerboard_frame_and_grid():
    frame, grid = camera_frame_and_grid()
    for row in range(8):
        for column in range(8):
            y, x = 160 + row * 40, 160 + column * 40
            frame[y : y + 40, x : x + 40] = 45 if (row + column) % 2 else 200
    return frame, grid


def test_occupation_test_uses_post_settle_frames_and_projects_mapped_squares() -> None:
    app = QApplication.instance() or QApplication([])
    frame, grid = camera_frame_and_grid()
    projector = ProjectorWindow()
    projector.resize(640, 640)
    projector.set_projector_grid(grid)
    projector.show()
    app.processEvents()
    parent = QWidget()
    parent._projector_window = projector
    parent._latest_frame = frame
    parent._calibration_result = SimpleNamespace(
        mapping=SimpleNamespace(camera_grid=grid),
    )
    parent._board_quarter_turns = 2
    parent._physical_board_square = lambda row, col: rotate_square(row, col, 2)
    probabilities = np.zeros((8, 8), np.float32)
    probabilities[0, 0] = 0.75
    probabilities[0, 1] = 0.9
    probabilities[7, 7] = 0.74
    white = np.ones_like(probabilities)
    white[0, 0] = 0.5
    white[0, 1] = 0.49
    model = MagicMock(occupancy_threshold=0.75)
    model.predict.return_value = BoardProbabilities(probabilities, white)
    dialog = OccupationTest(parent, model)
    try:
        dialog.start()
        parent._latest_frame = frame.copy()
        dialog._step()
        dialog._step()
        model.predict.assert_not_called()
        baseline = projector.grab().toImage()

        parent._latest_frame = frame.copy()
        dialog._step()
        model.predict.assert_called_once()
        prediction = projector.grab().toImage()
        assert prediction.pixelColor(460, 460) == PROJECTED_LEGAL_MOVE
        assert prediction.pixelColor(420, 460) == PROJECTED_ILLEGAL_MOVE
        assert prediction.pixelColor(180, 180) == baseline.pixelColor(180, 180)

        dialog._step()
        assert projector.grab().toImage() == baseline
        projector.hide()
        dialog._step()
        assert "no longer available" in dialog._status.text()
        assert projector.output_mode == "black"
    finally:
        dialog.clear()
        projector.close()


def test_training_window_is_nonmodal_and_can_reopen_or_cancel(tmp_path, monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "train_board_recognition.py").write_text(
        "import time\ntime.sleep(30)\n", encoding="utf-8",
    )
    models = tmp_path / "models"
    monkeypatch.setattr(whole_board_tools, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(whole_board_tools, "_TEST_MODELS", models)
    parent = QWidget()
    parent.show()
    tools = WholeBoardVisionTools.__new__(WholeBoardVisionTools)
    tools.window = parent
    tools.board_dataset = SimpleNamespace(root=tmp_path)
    tools._training_dialog = None
    tools._diagnostic_dialog = None
    tools.train_occupation()
    dialog = tools._training_dialog
    assert dialog is not None
    try:
        assert dialog._process.waitForStarted(5000)
        assert not dialog.isModal()
        assert app.activeModalWidget() is None
        pid = dialog._process.processId()
        dialog.close()
        assert not dialog.isVisible()
        assert dialog._process.state() == QProcess.ProcessState.Running
        tools.train_occupation()
        assert tools._training_dialog is dialog
        assert dialog.isVisible()
        assert dialog._process.processId() == pid

        finished = QSignalSpy(dialog._process.finished)
        dialog._button.click()
        assert finished.count() or finished.wait(5000)
        assert "Training cancelled" in dialog._status.text()
        assert not list(models.iterdir())
        dialog._button.click()
        assert tools._training_dialog is None
    finally:
        tools.close()
        parent.close()


def test_occupation_candidate_is_published_only_after_inference(tmp_path, monkeypatch) -> None:
    staging = tmp_path / ".training"
    staging.mkdir()
    (staging / "board-recognition.onnx").write_bytes(b"candidate")
    (staging / "board-recognition.json").write_text("{}", encoding="utf-8")
    previous = tmp_path / "1"
    previous.mkdir()
    (previous / "board-recognition.onnx").write_bytes(b"prior model")
    new = tmp_path / "2"
    model = MagicMock()
    factory = MagicMock(return_value=model)
    monkeypatch.setattr(whole_board_tools, "BoardRecognitionModel", factory)
    model.predict.side_effect = ValueError("invalid graph")
    with pytest.raises(ValueError, match="invalid graph"):
        whole_board_tools._publish_occupation_candidate(staging, new)
    assert not new.exists()

    model.predict.side_effect = None
    grid = np.zeros((8, 8), np.float32)
    model.predict.return_value = BoardProbabilities(grid, grid)
    whole_board_tools._publish_occupation_candidate(staging, new)
    factory.assert_called_with(staging / "board-recognition.onnx")
    assert not staging.exists()
    assert (new / "board-recognition.onnx").read_bytes() == b"candidate"
    assert (new / "board-recognition.json").is_file()
    assert (previous / "board-recognition.onnx").read_bytes() == b"prior model"


def test_retraining_preserves_validation_sessions_when_captures_are_added(tmp_path) -> None:
    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1)
    dataset.register_piece_set(1, STANDARD_EQUIPMENT_INVENTORY)
    image = np.zeros((CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3), np.uint8)

    def capture(session: str) -> str:
        return dataset.save_board_capture(
            image, {(0, 0): "K"}, requested_position=None,
            verification_status="verified", training_mask=[True] * 64,
            capture_type="generated", frame_timestamp="2026-12-10T12:00:00+00:00",
            session_id=session, board_id=1, piece_set_id=1,
        )

    held_out = capture("first")
    original_training = capture("second")
    _partition_captures(dataset)
    capture("first")
    added_training = capture("earlier")
    training, validation = _partition_captures(dataset)
    assert {item.capture_id for item in training} == {original_training, added_training}
    assert [item.capture_id for item in validation] == [held_out]


@pytest.mark.parametrize("turns", [0, 2])
def test_training_orientation_requires_dark_bottom_left(turns) -> None:
    frame, grid = checkerboard_frame_and_grid()
    canonical = board_region(_training_image(frame, grid, turns))
    assert canonical[-64, 64].tolist() == [45, 45, 45]
    with pytest.raises(ValueError, match="bottom-left square must be dark"):
        _training_image(frame, grid, turns + 1)
    with pytest.raises(ValueError, match="not have enough contrast"):
        _training_image(np.zeros_like(frame), grid, turns)


def test_canonical_capture_requires_and_retains_complete_12x12_view() -> None:
    frame, grid = camera_frame_and_grid()

    canonical = canonical_board_image(
        frame,
        grid,
        0,
        pixels_per_square=32,
    )

    assert canonical.shape == (384, 384, 3)
    assert board_region(canonical).shape == (256, 256, 3)

    clipped = grid.copy()
    clipped[:, :, 0] -= 140
    with pytest.raises(ValueError, match="two square-widths"):
        canonical_board_image(
            frame,
            clipped,
            0,
            pixels_per_square=32,
        )


def test_fen_piece_placement_round_trips_illegal_positions() -> None:
    position = {(0, 0): "K", (3, 4): "q", (7, 7): "P"}
    encoded = fen_piece_placement(position)
    assert encoded == "K7/8/8/4q3/8/8/8/7P"
    assert parse_fen_piece_placement(encoded) == position


def test_dataset_stores_one_hashed_image_and_independent_equipment(tmp_path) -> None:
    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1, name="Board one")
    dataset.register_piece_set(
        2,
        {"white_king": 1, "black_king": 1},
        name="Set two",
    )
    image = np.zeros(
        (CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3),
        np.uint8,
    )

    capture_id = dataset.save_board_capture(
        image,
        {(0, 0): "K", (7, 7): "k"},
        requested_position=None,
        verification_status="partially_verified",
        training_mask=[True] * 63 + [False],
        capture_type="gameplay",
        frame_timestamp="2026-12-10T12:00:00+00:00",
        session_id="game-1",
        board_id=1,
        piece_set_id=2,
    )

    capture = dataset.captures("board")[0]
    assert capture.capture_id == capture_id
    assert capture.board_id == 1
    assert capture.piece_set_id == 2
    assert capture.training_mask[-1] is False
    stored = (tmp_path / capture.image_path).read_bytes()
    assert hashlib.sha256(stored).hexdigest() == capture.image_sha256
    assert dataset.image(capture).shape == image.shape


@pytest.mark.parametrize("sparse_board", [False, True])
def test_generated_capture_saves_for_training_and_capture_only_advances(
    tmp_path, monkeypatch, sparse_board: bool,
) -> None:
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    initial = {(0, 0): "K"}
    arranged = {(1, 2): "K", (2, 4): "q"} if sparse_board else {(1, 2): "K"}
    following = {(3, 4): "q"}
    generate = MagicMock(side_effect=[initial, arranged, following, initial])
    monkeypatch.setattr(
        "src.chess_camera.whole_board_tools.generated_training_position", generate,
    )
    random_illumination = MagicMock(side_effect=[10, 60, 35, 40])
    monkeypatch.setattr(whole_board_tools, "randint", random_illumination)
    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1)
    dataset.register_piece_set(2, STANDARD_EQUIPMENT_INVENTORY)
    frame, grid = checkerboard_frame_and_grid()
    projector = SimpleNamespace(
        output_mode="black", set_projector_grid=MagicMock(), clear_projector_grid=MagicMock(),
        isVisible=lambda: True,
    )
    projector.set_board_illumination_percent = MagicMock(
        side_effect=lambda percent: setattr(
            projector, "effective_board_illumination_percent", percent,
        )
    )
    projector.show_training_position = MagicMock(
        side_effect=lambda _pieces: setattr(projector, "output_mode", "training_position")
    )
    window = SimpleNamespace(
        _latest_frame=frame,
        _calibration_result=SimpleNamespace(mapping=SimpleNamespace(camera_grid=grid)),
        _board_quarter_turns=0,
        _black_projector=MagicMock(
            side_effect=lambda: setattr(projector, "output_mode", "black")
        ),
        _board_illumination_percent=20,
        _projector_window=projector,
        _open_projector=MagicMock(return_value=True),
        _physical_board_square=lambda row, column: (row, column),
        _cancel_pending_alignment_mapping=MagicMock(),
        _suspend_selected_square=MagicMock(),
        _alignment_monitor=MagicMock(),
    )
    tools = SimpleNamespace(
        window=window, board_dataset=dataset, session_id="generated",
        board_id=1, piece_set_id=2, show_explorer=MagicMock(),
    )
    collector = GeneratedPositionCollector(tools, parent)
    collector.show()
    buttons = {button.text(): button for button in collector.findChildren(QPushButton)}
    assert "Project position" not in buttons
    window._open_projector.assert_called_once()
    projector.show_training_position.assert_called_once_with(((0, 0, "WK"),))
    assert projector.output_mode == "training_position"
    window._alignment_monitor.set_paused.assert_called_once()
    buttons["New position"].click()
    if sparse_board:
        projector.show_training_position.assert_called_with(((1, 2, "WK"), (2, 4, "BQ")))
    else:
        projector.show_training_position.assert_called_with(((1, 2, "WK"),))
    capture = buttons["Capture only"]
    capture.click()
    assert projector.output_mode == "black"
    projector.set_board_illumination_percent.assert_called_with(10)
    collector._capture_timer.stop()
    collector._capture()
    assert dataset.captures() == []
    projector.set_board_illumination_percent.assert_called_with(20)
    assert collector._position == arranged
    assert projector.show_training_position.call_count == 2
    generate.assert_called_with(initial)
    capture.click()
    window._latest_frame = frame.copy()
    collector._capture_timer.stop()
    collector._capture()
    [record] = dataset.captures("board")
    assert record.metadata["illumination_level"] == 60
    projector.set_board_illumination_percent.assert_called_with(20)
    assert record.fen_piece_placement == fen_piece_placement(arranged)
    assert record.requested_fen_piece_placement == record.fen_piece_placement
    assert record.verification_status == "verified"
    [(_, occupancy, colour, mask)] = prepare_records(dataset, [record])
    assert mask.sum() == 64
    assert occupancy.sum() == len(arranged)
    assert occupancy[0, 1, 2] == colour[0, 1, 2] == 1
    if sparse_board:
        assert occupancy[0, 2, 4] == 1
        assert colour[0, 2, 4] == 0
    tools.show_explorer.assert_not_called()
    generate.assert_called_with(arranged)
    assert collector._position == following
    assert projector.output_mode == "training_position"
    projector.show_training_position.assert_called_with(((3, 4, "BQ"),))

    buttons["Capture and review"].click()
    window._latest_frame = frame.copy()
    collector._capture_timer.stop()
    collector._capture()
    reviewed = next(item for item in dataset.captures() if item.capture_id != record.capture_id)
    assert reviewed.verification_status == "verified"
    assert reviewed.metadata["illumination_level"] == 35
    assert random_illumination.call_args_list == [((10, 60), {})] * 3
    assert all(reviewed.training_mask)
    tools.show_explorer.assert_called_once_with(capture_id=reviewed.capture_id)
    assert collector._position == following
    assert projector.output_mode == "black"

    window._calibration_result = None
    window._saved_collection_projection_grid = MagicMock(
        return_value=(tmp_path / "before-recovery.json", grid),
    )
    buttons["New position"].click()
    assert projector.output_mode == "training_position"
    projector.set_projector_grid.assert_called_once_with(grid)
    assert "projection only" in collector._status.text()
    capture.click()
    assert projector.output_mode == "training_position"
    assert not collector._capture_timer.isActive()
    assert len(dataset.captures()) == 2
    window._calibration_result = SimpleNamespace(mapping=SimpleNamespace(camera_grid=grid))
    capture.click()
    projector.set_board_illumination_percent.assert_called_with(40)
    window._calibration_result = None
    collector.close()
    assert not collector._capture_timer.isActive()
    assert len(dataset.captures()) == 2
    projector.set_board_illumination_percent.assert_called_with(20)
    assert projector.output_mode == "black"
    projector.clear_projector_grid.assert_called_once_with()
    app.processEvents()


def test_capture_property_corrections_preserve_review_and_provenance(
    tmp_path, monkeypatch,
) -> None:
    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1, name="Original")
    dataset.register_board(2, name="Corrected")
    dataset.register_piece_set(1, STANDARD_EQUIPMENT_INVENTORY)
    dataset.register_piece_set(2, STANDARD_EQUIPMENT_INVENTORY)
    capture_id = dataset.save_board_capture(
        np.zeros((CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3), np.uint8),
        {(0, 0): "K"},
        requested_position={(0, 1): "K"},
        verification_status="verified",
        training_mask=[True] * 64,
        capture_type="generated",
        frame_timestamp="2026-12-10T12:00:00+00:00",
        session_id="run",
        board_id=1,
        piece_set_id=1,
        metadata={"illumination_level": 20, "label_provenance": "proposal"},
    )
    [original] = dataset.captures()
    with pytest.raises(ValueError, match="registered"):
        dataset.edit_capture_properties(
            capture_id, board_id=2, piece_set_id=99, illumination=0, notes="Wrong",
        )
    assert dataset.captures() == [original]

    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    explorer = ImageExplorer(dataset, parent)
    draft = "8/8/8/8/8/8/8/k7"
    explorer._fen.setText(draft)
    explorer._fen.textEdited.emit(draft)
    assert explorer._board.pieces == {(7, 0): "k"}

    assert not explorer.findChildren(QDialog)
    board = explorer._board_selector
    piece_set = explorer._piece_set_selector
    assert board.itemText(board.findData(2)) == "2 — Corrected"
    board.setCurrentIndex(board.findData(2))
    piece_set.setCurrentIndex(piece_set.findData(2))
    explorer._illumination.setValue(0)
    explorer._notes.setPlainText("Corrected\nSecond line\nThird line")
    assert "Unsaved capture properties" in explorer._edit_state.text()
    assert dataset.captures() == [original]
    with monkeypatch.context() as patch:
        patch.setattr(
            dataset, "edit_capture_properties",
            MagicMock(side_effect=sqlite3.OperationalError("database is locked")),
        )
        explorer._illumination.editingFinished.emit()
        assert "Properties not saved: database is locked" in explorer._edit_state.text()
        assert not explorer._accept_image.styleSheet()
        assert dataset.captures() == [original]
    explorer._illumination.editingFinished.emit()
    assert "Unsaved capture properties" not in explorer._edit_state.text()
    assert explorer._fen.text() == draft
    assert explorer._board.pieces == {(7, 0): "k"}
    assert explorer._illumination.value() == 0
    explorer._fen.setText("invalid")
    explorer._fen.editingFinished.emit()
    assert "Label not saved" in explorer._edit_state.text()
    assert dataset.captures()[0].fen_piece_placement == original.fen_piece_placement
    monkeypatch.setattr(
        QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Discard,
    )
    explorer.close()
    app.processEvents()
    [edited] = dataset.captures()
    assert (edited.board_id, edited.piece_set_id) == (2, 2)
    assert edited.metadata == {
        "illumination_level": 0, "notes": "Corrected\nSecond line\nThird line",
        "label_provenance": "proposal",
        "review_pending_acceptance": True,
    }
    assert edited.verification_status == original.verification_status
    assert edited.training_mask == original.training_mask
    assert edited.fen_piece_placement == original.fen_piece_placement
    assert edited.requested_fen_piece_placement == original.requested_fen_piece_placement
    assert edited.capture_type == original.capture_type
    assert edited.image_sha256 == original.image_sha256
    with closing(sqlite3.connect(dataset.path)) as connection:
        assert connection.execute(
            "SELECT field FROM capture_revisions WHERE capture_id=? ORDER BY field",
            (capture_id,),
        ).fetchall() == [
            ("board_id",), ("illumination_level",), ("notes",), ("piece_set_id",),
        ]


def test_explorer_layout_and_window_placement(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    dataset = WholeBoardDataset.create(tmp_path / "data")
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    explorer = ImageExplorer(dataset, parent, settings=settings)
    explorer.resize(750, 650)
    explorer.move(45, 50)
    explorer.show()
    app.processEvents()

    fields = (explorer._board_selector, explorer._piece_set_selector, explorer._illumination)
    assert len({field.x() for field in fields}) == 1
    assert fields[0].y() < fields[1].y() < fields[2].y()
    assert all(field.width() >= field.fontMetrics().horizontalAdvance("00000") for field in fields)
    notes = explorer._notes
    assert notes.x() > fields[-1].geometry().right()
    right_margin = explorer.layout().contentsMargins().right()
    assert notes.geometry().right() + 1 == explorer.width() - right_margin
    notes.setPlainText("First\nSecond\nThird")
    app.processEvents()
    last_line = notes.textCursor()
    last_line.movePosition(QTextCursor.MoveOperation.End)
    assert notes.viewport().rect().contains(notes.cursorRect(last_line))

    assert explorer.windowFlags() & Qt.WindowType.WindowMaximizeButtonHint
    normal_geometry = explorer.geometry()
    explorer.showMaximized()
    app.processEvents()
    assert abs(explorer._board.width() - explorer._image.width()) <= 1
    explorer.close()
    reopened = ImageExplorer(dataset, parent, settings=settings)
    reopened.show()
    app.processEvents()
    assert reopened.isMaximized()
    reopened.showNormal()
    app.processEvents()
    available = reopened.screen().availableGeometry()
    if available.contains(normal_geometry):
        assert reopened.geometry() == normal_geometry
    else:
        assert reopened.geometry().y() == normal_geometry.y()
        assert reopened.height() == normal_geometry.height()
    reopened.close()


def test_explorer_arrow_keys_navigate_without_interfering_with_edits(
    tmp_path, monkeypatch,
) -> None:
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1)
    dataset.register_piece_set(1, STANDARD_EQUIPMENT_INVENTORY)
    image = np.zeros((CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3), np.uint8)
    for column in range(2):
        dataset.save_board_capture(
            image, {(0, column): "K"}, requested_position=None,
            verification_status="verified", training_mask=[True] * 64,
            capture_type="generated", frame_timestamp="2026-12-10T12:00:00+00:00",
            session_id="run", board_id=1, piece_set_id=1,
        )
    first, second = dataset.captures()
    explorer = ImageExplorer(dataset, parent, capture_id=first.capture_id)
    explorer.show()
    app.processEvents()
    next_button = next(
        button for button in explorer.findChildren(QPushButton) if button.text() == "Next"
    )
    assert explorer.focusWidget() is next_button
    QTest.keyClick(next_button, Qt.Key.Key_Right)
    assert second.capture_id in explorer._details.text()
    QTest.keyClick(next_button, Qt.Key.Key_Right)
    assert second.capture_id in explorer._details.text()
    QTest.keyClick(next_button, Qt.Key.Key_Left)
    assert first.capture_id in explorer._details.text()

    explorer._notes.setFocus()
    QTest.keyClicks(explorer._notes, "draft")
    QTest.keyClick(explorer._notes, Qt.Key.Key_Left)
    assert explorer._notes.textCursor().position() == 4
    QTest.keyClick(explorer._notes, Qt.Key.Key_Right)
    QTest.keyClick(explorer._notes, Qt.Key.Key_Right)
    assert first.capture_id in explorer._details.text()

    confirm = MagicMock(return_value=QMessageBox.StandardButton.Cancel)
    monkeypatch.setattr(QMessageBox, "question", confirm)
    next_button.setFocus()
    QTest.keyClick(next_button, Qt.Key.Key_Right)
    confirm.assert_not_called()
    assert second.capture_id in explorer._details.text()
    assert dataset.captures()[0].metadata["notes"] == "draft"


def test_explorer_filters_disagreements_and_remembers_confirmed_labels(
    tmp_path, monkeypatch,
) -> None:
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1)
    dataset.register_piece_set(1, STANDARD_EQUIPMENT_INVENTORY)
    image = np.zeros((CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3), np.uint8)
    capture_id = dataset.save_board_capture(
        image, {(0, 0): "K"}, requested_position=None,
        verification_status="verified", training_mask=[True] * 64,
        capture_type="generated", frame_timestamp="2026-12-10T12:00:00+00:00",
        session_id="run", board_id=1, piece_set_id=1,
    )
    occupancy = np.zeros((8, 8), np.float32)
    occupancy[0, :2] = 0.9
    white = np.zeros_like(occupancy)
    model = MagicMock(occupancy_threshold=0.5)
    model.predict.return_value = BoardProbabilities(occupancy, white)
    monkeypatch.setattr(whole_board_tools, "_load_test_model", lambda: model)

    explorer = ImageExplorer(dataset, parent, capture_id=capture_id)
    explorer._filter.setCurrentIndex(1)
    explorer._scan_image()
    assert explorer._board.reconciliation_squares == {(0, 0), (0, 1)}
    assert "a8, b8" in explorer._disagreement_status.text()

    explorer._set_square_piece((0, 0), "K")
    explorer._set_square_piece((0, 1), "n")
    assert not explorer._board.reconciliation_squares
    assert explorer._captures[0].capture_id == capture_id
    assert explorer._accept_image.styleSheet()
    [saved] = dataset.captures("board")
    assert saved.verified_squares == {0, 1}
    assert all(saved.training_mask)

    reopened = ImageExplorer(dataset, parent, capture_id=capture_id)
    reopened._filter.setCurrentIndex(1)
    reopened._scan_image()
    assert not reopened._captures
    reopened._filter.setCurrentIndex(2)
    assert reopened._board.reconciliation_squares == {(0, 0)}
    reopened._fen.setText("Qn6/8/8/8/8/8/8/8")
    reopened._fen.textEdited.emit(reopened._fen.text())
    reopened._fen.editingFinished.emit()
    assert dataset.captures("board")[0].verified_squares == {1}
    reopened._filter.setCurrentIndex(1)
    assert reopened._board.reconciliation_squares == {(0, 0)}
    before_accept = dataset.captures("board")[0]
    assert reopened._accept_image.isEnabled()
    assert reopened._accept_image.styleSheet()
    reopened._accept_image.click()
    assert not reopened._captures
    [accepted] = dataset.captures("board")
    assert accepted.verified_squares == set(range(64))
    assert accepted.fen_piece_placement == before_accept.fen_piece_placement
    assert accepted.training_mask == before_accept.training_mask
    assert accepted.verification_status == before_accept.verification_status
    assert "review_pending_acceptance" not in accepted.metadata
    reopened._filter.setCurrentIndex(0)
    assert not reopened._accept_image.styleSheet()
    assert not reopened._accept_image.isEnabled()
    app.processEvents()


def test_explorer_square_menu_autosaves_piece_and_training_mask(
    tmp_path, monkeypatch,
) -> None:
    def unexpected_warning(_parent: QWidget, title: str, message: str) -> None:
        pytest.fail(f"{title}: {message}")

    monkeypatch.setattr(QMessageBox, "warning", unexpected_warning)
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1)
    dataset.register_piece_set(1, STANDARD_EQUIPMENT_INVENTORY)
    capture_id = dataset.save_board_capture(
        np.zeros((CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3), np.uint8),
        {(0, 0): "K", (0, 1): "P"}, requested_position=None,
        verification_status="verified", training_mask=[True] * 64,
        capture_type="generated", frame_timestamp="2026-12-10T12:00:00+00:00",
        session_id="run", board_id=1, piece_set_id=1,
    )
    explorer = ImageExplorer(dataset, parent, capture_id=capture_id)
    explorer.show()
    app.processEvents()
    board = explorer._board
    size = min(board.width(), board.height())

    def choose(column: int, *labels: str) -> None:
        point = QPoint(
            (board.width() - size) // 2 + size * (2 * column + 1) // 16,
            (board.height() - size) // 2 + size // 16,
        )
        QApplication.sendEvent(
            board, QContextMenuEvent(
                QContextMenuEvent.Reason.Mouse, point, board.mapToGlobal(point),
            ),
        )
        popup = QApplication.activePopupWidget()
        assert isinstance(popup, QMenu)
        try:
            menu = popup
            for label in labels[:-1]:
                submenu = next(
                    action.menu() for action in menu.actions() if action.text() == label
                )
                assert submenu is not None
                menu = submenu
            next(action for action in menu.actions() if action.text() == labels[-1]).trigger()
        finally:
            popup.close()

    choose(0, "Black", "Knight")
    choose(1, "Empty")
    choose(0, "Exclude this square from training")
    assert board.pieces == {(0, 0): "n"}
    assert "Squares excluded from training: 1." in explorer._edit_state.text()

    [saved] = dataset.captures()
    assert saved.fen_piece_placement == "n7/8/8/8/8/8/8/8"
    assert saved.training_mask == (False,) + (True,) * 63
    assert saved.verification_status == "verified"

    choose(0, "Include this square in training")
    assert all(dataset.captures()[0].training_mask)

    before = dataset.captures()[0]
    choose(2, "Verify current label")
    assert explorer._fen.text() == before.fen_piece_placement
    [confirmed] = dataset.captures()
    assert confirmed.fen_piece_placement == before.fen_piece_placement
    assert confirmed.training_mask == before.training_mask
    assert confirmed.verified_squares == before.verified_squares | {2}


def test_explorer_preserves_board_colours_and_distinguishes_exclusion_from_deletion(
    tmp_path, monkeypatch,
) -> None:
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1)
    dataset.register_piece_set(1, STANDARD_EQUIPMENT_INVENTORY)
    capture_id = dataset.save_board_capture(
        np.zeros((CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3), np.uint8),
        {(0, 0): "K"}, requested_position=None, verification_status="partially_verified",
        training_mask=[True] + [False] * 63, capture_type="gameplay",
        frame_timestamp="2026-12-10T12:00:00+00:00", session_id="run",
        board_id=1, piece_set_id=1,
    )
    [original] = dataset.captures()
    original_image = dataset.root / original.image_path
    dataset.save_prediction(capture_id, "digest", "board", {"prediction": 0.1})
    dataset.freeze_partition("board", "test", [capture_id])
    explorer = ImageExplorer(dataset, parent)
    explorer.show()
    app.processEvents()
    buttons = {button.text(): button for button in explorer.findChildren(QPushButton)}
    assert "Verify all" not in buttons
    assert "Review status" not in explorer._details.text()
    image = explorer._board.grab().toImage()
    size = min(image.width(), image.height())
    left = (image.width() - size) / 2
    bottom_rank = int((image.height() - size) / 2 + size * 15 / 16)
    assert image.pixelColor(int(left + size * 15 / 16), bottom_rank) == LICHESS_LIGHT
    assert image.pixelColor(int(left + size / 16), bottom_rank) == LICHESS_DARK
    assert image.pixelColor(
        int(left + size * 0.1 / 8),
        int((image.height() - size) / 2 + size * 7.1 / 8),
    ) == LICHESS_DARK
    assert "Save changes" not in buttons and "Save properties" not in buttons
    assert buttons["Accept image"].isEnabled()

    explorer._board.square_clicked.emit(0, 0)
    assert not buttons["Accept image"].styleSheet()
    draft = "8/8/8/8/8/8/8/k7"
    explorer._fen.setText(draft)
    explorer._fen.textEdited.emit(draft)
    explorer._notes.setPlainText("Unsaved note")
    assert "Unsaved" in explorer._edit_state.text()
    assert dataset.captures() == [original]
    explorer._fen.editingFinished.emit()
    [saved] = dataset.captures()
    assert saved.verification_status == "partially_verified"
    assert saved.fen_piece_placement == draft
    assert saved.training_mask == original.training_mask
    assert "notes" not in saved.metadata
    assert explorer._notes.toPlainText() == "Unsaved note"

    monkeypatch.setattr(
        QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Discard,
    )
    buttons["Exclude from training"].click()
    [excluded] = dataset.captures()
    assert excluded.verification_status == "rejected"
    assert buttons["Exclude from training"].text() == "Excluded from training"
    assert not buttons["Exclude from training"].isEnabled()
    assert excluded.training_mask == saved.training_mask
    assert original_image.is_file()
    monkeypatch.setattr(
        QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Cancel,
    )
    buttons["Delete"].click()
    assert dataset.captures() == [excluded]
    monkeypatch.setattr(
        QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Yes,
    )
    buttons["Delete"].click()
    assert dataset.captures() == []
    assert not original_image.exists()
    with closing(sqlite3.connect(dataset.path)) as connection:
        for table in ("capture_revisions", "predictions", "partitions"):
            assert connection.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)
    explorer.close()


def test_generated_positions_change_at_least_sixteen_occupied_squares() -> None:
    small = {(1, column): "p" for column in range(8)}
    started_sparse = False
    advanced_to_sparse = False
    for seed in range(64):
        generator = random.Random(seed)
        first = generated_training_position(random_source=generator)
        second = generated_training_position(small, random_source=generator)
        third = generated_training_position(second, random_source=generator)
        after_sparse = generated_training_position(
            {(1, 0): "p"}, random_source=generator,
        )

        assert len(set(small) ^ set(second)) >= 16
        assert len(set(second) ^ set(third)) >= 16
        assert len({(1, 0)} ^ set(after_sparse)) >= 16
        started_sparse |= 1 <= len(first) <= 5
        advanced_to_sparse |= 1 <= len(third) <= 5
        for position in (first, second, third):
            assert 1 <= len(position) <= 5 or 8 <= len(position) <= 24
            for piece, maximum in STANDARD_PIECE_INVENTORY.items():
                assert tuple(position.values()).count(piece) <= maximum
    assert started_sparse and advanced_to_sparse


def test_explorer_autosaves_obstruction_label_on_enter(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1)
    dataset.register_piece_set(1, STANDARD_EQUIPMENT_INVENTORY)
    image = np.zeros(
        (CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3),
        np.uint8,
    )
    capture_id = dataset.save_obstruction_capture(
        image,
        "unknown",
        verification_status="unverified",
        capture_type="gameplay",
        frame_timestamp="2026-12-10T12:00:00+00:00",
        session_id="game-1",
        board_id=1,
        piece_set_id=1,
    )

    explorer = ImageExplorer(dataset, parent, task="obstruction", capture_id=capture_id)
    explorer.show()
    app.processEvents()
    assert "Save label" not in {button.text() for button in explorer.findChildren(QPushButton)}
    explorer._fen.setFocus()
    explorer._fen.selectAll()
    QTest.keyClicks(explorer._fen, "clear")
    assert dataset.captures("obstruction")[0].obstruction_label == "unknown"
    QTest.keyClick(explorer._fen, Qt.Key.Key_Return)

    capture = dataset.captures("obstruction")[0]
    assert capture.obstruction_label == "clear"
    assert capture.verification_status == "verified"
    assert explorer.isVisible()
    explorer.close()


@pytest.mark.parametrize("colour_threshold", [0.49, 0.5, 0.8])
def test_board_model_returns_spatial_heads_and_detector_stabilizes(
    tmp_path,
    monkeypatch,
    colour_threshold: float,
) -> None:
    model_path = tmp_path / "board.onnx"
    model_bytes = b"board model"
    model_path.write_bytes(model_bytes)
    model_path.with_suffix(".json").write_text(json.dumps({
        "schema_version": 1,
        "input_size": 512,
        "input_channels": 3,
        "output_order": ["occupancy", "white"],
        "square_order": "a8-h8,...,a1-h1",
        "occupancy_threshold": 0.5,
        "occupancy_uncertainty": 0.1,
        "colour_confidence_threshold": colour_threshold,
        "onnx_sha256": hashlib.sha256(model_bytes).hexdigest(),
    }))

    class Network:
        def setInput(self, value):
            assert value.shape == (1, 3, 512, 512)

        def getUnconnectedOutLayersNames(self):
            return ("occupancy", "white")

        def forward(self, _names):
            occupancy = np.full((1, 1, 8, 8), -3.0, np.float32)
            occupancy[0, 0, 0, 0] = 3.0
            return occupancy, np.zeros((1, 1, 8, 8), np.float32)

    monkeypatch.setattr(
        "src.chess_camera.board_recognition.cv2.dnn.readNetFromONNX",
        lambda _path: Network(),
    )
    if colour_threshold < 0.5:
        with pytest.raises(ValueError, match="thresholds are invalid"):
            BoardRecognitionModel(model_path)
        return
    model = BoardRecognitionModel(model_path)
    canonical = np.zeros(
        (CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3),
        np.uint8,
    )
    assert prepare_board_input(canonical).shape == (3, 512, 512)

    class Predictor:
        occupancy_threshold = 0.5
        occupancy_uncertainty = 0.1
        colour_confidence_threshold = 0.8
        model_digest = "test"

        def predict(self, _canonical):
            return model.predict(canonical)

    frame, grid = camera_frame_and_grid()
    detector = BoardRecognitionDetector(model=Predictor())
    assert detector.observe(frame, grid).result is None
    assert detector.observe(frame, grid).result is None
    result = detector.observe(frame, grid).result
    assert result is not None
    assert result.occupied_squares == frozenset({(0, 0)})


def test_obstruction_model_uses_unmasked_rgb_current_image(
    tmp_path,
    monkeypatch,
) -> None:
    model_path = tmp_path / "obstruction.onnx"
    model_bytes = b"obstruction model"
    model_path.write_bytes(model_bytes)
    model_path.with_suffix(".json").write_text(json.dumps({
        "schema_version": 1,
        "input_size": 256,
        "input_channels": 3,
        "threshold": 0.5,
        "uncertainty": 0.1,
        "onnx_sha256": hashlib.sha256(model_bytes).hexdigest(),
    }))

    class Network:
        def setInput(self, value):
            assert value.shape == (1, 3, 256, 256)

        def forward(self):
            return np.array([[2.0]], np.float32)

    monkeypatch.setattr(
        "src.chess_camera.obstruction_ai.cv2.dnn.readNetFromONNX",
        lambda _path: Network(),
    )
    model = ObstructionAiModel(model_path)
    image = np.zeros(
        (CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3),
        np.uint8,
    )
    assert prepare_obstruction_input(image).shape == (3, 256, 256)
    assert model.classify(model.predict(image)) == "obstructed"


def test_training_networks_have_required_output_contracts() -> None:
    import torch

    board = WholeBoardVisionNet()
    occupancy, colour = board(torch.zeros((2, 3, 512, 512)))
    assert occupancy.shape == (2, 1, 8, 8)
    assert colour.shape == (2, 1, 8, 8)
    assert board.occupancy_head.weight is not board.colour_head.weight

    obstruction = ObstructionVisionNet()
    assert obstruction(torch.zeros((2, 3, 256, 256))).shape == (2,)


def test_board_loss_excludes_untrusted_and_empty_colour_labels() -> None:
    import torch

    occupancy_logits = torch.zeros((1, 1, 8, 8))
    colour_logits = torch.zeros((1, 1, 8, 8))
    occupancy = torch.zeros((1, 1, 8, 8))
    colour = torch.ones((1, 1, 8, 8))
    mask = torch.zeros((1, 1, 8, 8))
    occupancy[0, 0, 0, 0] = 1
    mask[0, 0, 0, 0] = 1

    first = board_loss(
        occupancy_logits,
        colour_logits,
        occupancy,
        colour,
        mask,
        colour_weight=1,
    )
    colour[0, 0, 0, 1] = 0
    second = board_loss(
        occupancy_logits,
        colour_logits,
        occupancy,
        colour,
        mask,
        colour_weight=1,
    )

    assert first == second


def test_validation_selects_data_driven_board_and_safe_obstruction_thresholds(
) -> None:
    board_threshold, score = select_binary_threshold(
        np.asarray([0.1, 0.2, 0.8, 0.9], np.float32),
        np.asarray([0, 0, 1, 1], np.float32),
    )
    obstruction_threshold, metrics = select_safe_threshold(
        np.asarray([0.1, 0.2, 0.45, 0.8], np.float32),
        np.asarray([0, 0, 1, 1], np.float32),
    )

    assert 0.2 < board_threshold <= 0.8
    assert score == 1.0
    assert obstruction_threshold > 0.45
    assert metrics["false_clear_rate"] == 0.0


@pytest.mark.parametrize("colour_threshold", [0.5, 0.8])
def test_gameplay_collection_reuses_every_tenth_accepted_frame(
    monkeypatch,
    colour_threshold: float,
) -> None:
    canonical = np.zeros(
        (CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3),
        np.uint8,
    )
    monkeypatch.setattr(
        "src.chess_camera.whole_board_tools.canonical_board_image",
        lambda *_args: canonical,
    )
    frame, grid = checkerboard_frame_and_grid()
    occupancy = np.full((8, 8), 0.1, np.float32)
    occupancy[0, :2] = 0.9
    tools = WholeBoardVisionTools.__new__(WholeBoardVisionTools)
    tools.window = SimpleNamespace(
        _latest_frame=frame,
        _calibration_result=SimpleNamespace(mapping=SimpleNamespace(camera_grid=grid)),
        _board_quarter_turns=0,
        _board_illumination_percent=20,
        _occupancy_status=MagicMock(),
        _occupancy_detector=SimpleNamespace(
            model=SimpleNamespace(
                occupancy_threshold=0.5,
                occupancy_uncertainty=0.05,
                colour_confidence_threshold=colour_threshold,
                model_digest="model",
                predict=MagicMock(return_value=SimpleNamespace(
                    occupancy=occupancy,
                    white=np.full((8, 8), 0.5, np.float32),
                )),
            )
        ),
    )
    tools.board_dataset = SimpleNamespace(
        save_board_capture=MagicMock(return_value="capture"),
        save_prediction=MagicMock(),
    )
    tools.move_count = 0
    tools.capture_interval = 10
    tools.session_id = "game"
    tools.board_id = 1
    tools.piece_set_id = 2

    for _index in range(10):
        tools.capture_gameplay_position({(0, 0): "K", (0, 1): "k"})

    tools.board_dataset.save_board_capture.assert_called_once()
    call = tools.board_dataset.save_board_capture.call_args
    assert call.args[0] is canonical
    assert call.kwargs["capture_type"] == "gameplay"
    assert call.kwargs["metadata"]["move_number"] == 10
    assert call.kwargs["training_mask"][:2] == [colour_threshold == 0.5, False]
    assert all(call.kwargs["training_mask"][2:])
    tools.board_dataset.save_prediction.assert_called_once()
