import json
import os
import sys
from time import monotonic
from types import SimpleNamespace
from unittest.mock import MagicMock, call

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import cv2
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QFileDialog, QLabel, QMainWindow,
    QPlainTextEdit, QPushButton,
)
from PySide6.QtCore import QObject, QPoint, QProcess, QRect, QSettings, Qt, Signal
from PySide6.QtTest import QTest

from src.chess_camera.chess_position import (
    standard_position,
    starting_occupied_squares,
)
from src.chess_camera.chessboard_widget import rotate_square
from src.chess_camera.model_disagreement import ModelPrediction
from src.chess_camera.vision_collection import AiOccupancyCapture
from src.chess_camera.vision_collection import PieceColourAiCapture
from src.chess_camera.vision_data import (
    BOARD_ORIENTATIONS, VisionDataset, VisionSample, demonstration_samples,
)
from src.chess_camera.vision_tools import (
    VisionDataDialog, VisionReviewDialog, install_vision_tools, vision_discontinuity,
    vision_hand_observation, vision_move_accepted, vision_move_rejected,
    vision_submission,
)


@pytest.fixture(scope="module")
def application():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture(autouse=True)
def vision_settings(tmp_path, monkeypatch):
    class IsolatedSettings(QSettings):
        def __init__(self, *args):
            super().__init__(str(tmp_path / "vision.ini"), QSettings.Format.IniFormat)

    monkeypatch.setattr("src.chess_camera.vision_tools.QSettings", IsolatedSettings)
    monkeypatch.setattr(
        "src.chess_camera.vision_tools._VISION_DATA_ROOT",
        tmp_path / "vision-data",
    )
    return IsolatedSettings()


@pytest.fixture
def dataset(tmp_path):
    image = np.full((300, 300, 3), 100, np.uint8)
    grid = np.zeros((9, 9, 2), np.float32)
    grid[:, :, 0] = np.linspace(50, 250, 9)[None, :]
    grid[:, :, 1] = np.linspace(50, 250, 9)[:, None]
    _, samples = demonstration_samples(image, grid)
    result = VisionDataset.create(tmp_path)
    result.save(samples, 20_000_000)
    return result


def choose(combo, text):
    index = combo.findText(text)
    if index < 0:
        index = combo.findData(text)
    assert index >= 0
    combo.setCurrentIndex(index)
    combo.activated.emit(index)


def oriented_sample(kind, turns):
    size = 512 if kind == "hand" else 32
    scale = size // 32
    image = np.full((size, size, 3), 80, np.uint8)
    image[2 * scale:5 * scale, 14 * scale:19 * scale] = 20
    image[27 * scale:30 * scale, 14 * scale:19 * scale] = 255
    valid = np.full((size, size), 255, np.uint8)
    valid[scale, scale] = 0
    if kind == "hand":
        image[8 * scale:24 * scale, 8 * scale:24 * scale] = 0
        valid[8 * scale:24 * scale, 8 * scale:24 * scale] = 0
    image = np.ascontiguousarray(np.rot90(image, -turns))
    valid = np.ascontiguousarray(np.rot90(valid, -turns))
    images = (
        {"crop": image, "valid": valid} if kind == "occupancy" else
        {"current": image, "current_valid": valid}
    )
    return VisionSample(kind, "unknown", images, {"quarter_turns": turns}, "oriented")


@pytest.mark.parametrize("kind", ["occupancy", "hand"])
@pytest.mark.parametrize("turns", range(4))
def test_review_rotates_pictures_and_masks_without_changing_source(
    application, tmp_path, kind, turns,
):
    dataset = VisionDataset.create(tmp_path)
    original = oriented_sample(kind, turns)
    dataset.save([original], 20_000_000)
    dialog = VisionReviewDialog(dataset=dataset)
    try:
        for control in [dialog.after]:
            rendered = control.original.toImage()
            scale = 16 if kind == "hand" else 1
            assert rendered.pixelColor(16 * scale, 28 * scale).red() >= 250
            assert rendered.pixelColor(16 * scale, 3 * scale).red() <= 25
            assert rendered.pixelColor(scale, scale).getRgb()[:3] == (
                (120, 0, 120) if kind == "occupancy" else (60, 0, 60)
            )
        assert (
            BOARD_ORIENTATIONS[turns + 1]
            in dialog.observation_group.title()
        )
        stored = dataset.records()[0]
        assert stored.metadata["quarter_turns"] == turns
        assert not stored.reviewed
        for role, image in dataset.images(stored.sample_id).items():
            if "valid" in role:
                assert np.array_equal(image, original.images[role])
            else:
                difference = np.abs(
                    image.astype(np.int16)
                    - original.images[role].astype(np.int16)
                )
                assert float(np.mean(difference)) < 3
    finally:
        dialog.close()


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_live_preview_rotates_images_and_overlays_in_all_modes(
    application, monkeypatch, mode,
):
    window = QMainWindow()
    tools = install_vision_tools(window)
    frame = np.full((300, 300, 3), 80, np.uint8)
    frame[:100] = 200
    grid = np.zeros((9, 9, 2), np.float32)
    grid[:, :, 0] = np.linspace(80, 220, 9)[None, :]
    grid[:, :, 1] = np.linspace(80, 220, 9)[:, None]
    monkeypatch.setattr(tools, "live_source", lambda: (frame, grid))
    images = []
    monkeypatch.setattr(
        "src.chess_camera.vision_tools.show_image",
        lambda label, image: images.append(image.copy()),
    )
    dialog = VisionDataDialog(tools)
    try:
        dialog.show()
        dialog.view_mode.setCurrentIndex(mode)
        dialog.refresh_preview()
        unknown = images[-1]
        assert "Orientation unknown" in dialog.details.text()
        window._board_quarter_turns = 2
        dialog.refresh_preview()
        actual = images[-1].copy()
        expected = np.rot90(unknown, 2).copy()
        if mode == 0:
            yellow = (0, 255, 255)
            # Upright text is redrawn; exclude its antialiased yellow pixels.
            text_pixels = (
                ((actual[:, :, 1] == actual[:, :, 2]) & (actual[:, :, 1] > actual[:, :, 0]))
                | ((expected[:, :, 1] == expected[:, :, 2])
                   & (expected[:, :, 1] > expected[:, :, 0]))
            )
            actual[text_pixels] = expected[text_pixels] = 0
            glyph = np.zeros((30, 50, 3), np.uint8)
            cv2.putText(glyph, "0,0", (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, yellow, 1)
            assert np.array_equal(
                np.all(images[-1][900:930, 900:950] == yellow, axis=2),
                np.all(glyph == yellow, axis=2),
            )
        assert np.array_equal(actual, expected)
        assert "White at bottom" in dialog.details.text()
    finally:
        dialog.preview_timer.stop()
        dialog.close()
        window.close()


def test_recorded_preview_remembers_orientation_only_for_matching_contents(
    application, tmp_path, monkeypatch,
):
    window = QMainWindow()
    tools = install_vision_tools(window)
    frame = np.full((300, 300, 3), 80, np.uint8)
    grid = np.zeros((9, 9, 2), np.float32)
    grid[:, :, 0] = np.linspace(80, 220, 9)[None, :]
    grid[:, :, 1] = np.linspace(80, 220, 9)[:, None]
    image_path, grid_path = tmp_path / "frame.png", tmp_path / "grid.json"
    assert cv2.imwrite(str(image_path), frame)
    grid_path.write_text(json.dumps({"board": {"camera_grid": grid.tolist()}}))
    paths = iter([str(image_path), str(grid_path)] * 3)
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *args, **kwargs: (next(paths), ""),
    )
    dialog = VisionDataDialog(tools)
    try:
        dialog.load_recorded()
        choose(dialog.preview_orientation, "White at top")
    finally:
        dialog.preview_timer.stop()
        dialog.close()
    reopened = VisionDataDialog(tools)
    try:
        reopened.load_recorded()
        assert reopened.preview_orientation.currentText() == "White at top"
        assert reopened.preview_turns() == 2
        frame[0, 0] = 100
        assert cv2.imwrite(str(image_path), frame)
        reopened.load_recorded()
        assert reopened.preview_orientation.currentIndex() == 0
        assert reopened.preview_turns() is None
    finally:
        reopened.preview_timer.stop()
        reopened.close()
        window.close()


def test_tools_menu_is_passive_until_explicit_user_action(application):
    window = QMainWindow()
    tools = install_vision_tools(window)
    try:
        assert not tools.collecting
        assert tools.collector is None
        assert tools.dialog is None
        assert not tools.timer.isActive()
        menu = window.menuBar().actions()[0].menu()
        assert [action.text() for action in menu.actions()] == [
            "Vision data...",
        ]
        menu.actions()[0].trigger()
        assert tools.dialog is not None
        assert tools.dialog.isVisible()
        assert tools.reviewer is not None
        assert tools.reviewer.isVisible()
        assert tools.collector is None
        assert not tools.collecting
    finally:
        window.close()
        if tools.reviewer is not None:
            tools.reviewer.close()


def test_review_corrects_both_kinds_and_persists_original_labels(application, dataset):
    dialog = VisionReviewDialog(dataset=dataset)
    try:
        dialog.kind.setCurrentIndex(1)
        first = dialog.current()
        assert first is not None and first.kind == "occupancy"
        dialog.set_label(1)
        stored = next(item for item in dataset.records() if item.sample_id == first.sample_id)
        assert stored.label == "occupied"
        assert stored.original_label == "unknown"
        dialog.kind.setCurrentIndex(2)
        hand = dialog.current()
        assert hand is not None and hand.kind == "hand"
        dialog.set_label(1)
        stored = next(item for item in dataset.records() if item.sample_id == hand.sample_id)
        assert stored.label == "crossing"
        assert stored.reviewed
        assert dataset.records(training_only=True) == []
        dialog.discard()
        assert len(dataset.records()) == 7
    finally:
        dialog.close()


def test_single_record_review_and_discard_do_not_reload_all_records(
    application, dataset,
):
    dialog = VisionReviewDialog(dataset=dataset)
    try:
        dialog.kind.setCurrentIndex(1)
        records = MagicMock(side_effect=AssertionError("full reload"))
        dataset.records = records

        dialog.set_label(1)
        assert records.call_count == 0

        dialog.discard()
        assert records.call_count == 0
    finally:
        dialog.close()


def test_model_disagreement_filter_scans_and_reuses_prediction_after_correction(
    application,
    tmp_path,
    monkeypatch,
):
    source = oriented_sample("occupancy", 0)
    dataset = VisionDataset.create(tmp_path / "disagreements")
    identifier = dataset.save(
        [
            VisionSample(
                "occupancy",
                "empty",
                source.images,
                {"piece_colour": "none", "piece_type": "none"},
                "disagreements",
            )
        ],
        20_000_000,
        reviewed=True,
    )[0]
    scan = MagicMock(return_value={
        identifier: ModelPrediction(
            occupancy_probability=0.95,
            occupancy_threshold=0.5,
            occupancy_day_role="test day",
        )
    })
    monkeypatch.setattr(
        "src.chess_camera.vision_tools.disagreement_model_signature",
        lambda kind: ("model-digest",),
    )
    monkeypatch.setattr(
        "src.chess_camera.vision_tools.scan_model_predictions",
        scan,
    )
    dialog = VisionReviewDialog(dataset=dataset)
    try:
        dialog.kind.setCurrentIndex(1)
        dialog.label_filter.setCurrentText("Model disagreements")
        for _attempt in range(100):
            application.processEvents()
            if dialog.records:
                break
            QTest.qWait(5)

        assert [record.sample_id for record in dialog.records] == [identifier]
        assert "model predicts occupied" in dialog.status.text()
        assert "no label was changed automatically" in dialog.status.text()
        assert scan.call_count == 1

        dialog.set_label(1)

        assert not dialog.records
        assert scan.call_count == 1
        assert dataset.record(identifier).label == "occupied"
    finally:
        dialog.close()


def test_model_disagreement_filter_reports_scan_failure(
    application,
    dataset,
    monkeypatch,
):
    def fail(*args, **kwargs):
        raise ValueError("broken model")

    monkeypatch.setattr(
        "src.chess_camera.vision_tools.disagreement_model_signature",
        lambda kind: ("model-digest",),
    )
    monkeypatch.setattr(
        "src.chess_camera.vision_tools.scan_model_predictions",
        fail,
    )
    dialog = VisionReviewDialog(dataset=dataset)
    try:
        dialog.kind.setCurrentIndex(1)
        dialog.label_filter.setCurrentText("Model disagreements")
        for _attempt in range(100):
            application.processEvents()
            if "failed" in dialog.status.text():
                break
            QTest.qWait(5)

        assert dialog.records == []
        assert dialog.status.text() == (
            "Model disagreement scan failed: broken model"
        )
    finally:
        dialog.close()


def test_review_reopen_next_and_empty_dataset(application, dataset, tmp_path):
    first = VisionReviewDialog(dataset=dataset)
    identifier = first.current().sample_id
    first.navigate(1)
    first.close()
    stored = next(item for item in dataset.records() if item.sample_id == identifier)
    assert not stored.reviewed
    reopened = VisionReviewDialog(dataset=VisionDataset(dataset.path.parent))
    empty = VisionReviewDialog(dataset=VisionDataset.create(tmp_path / "empty"))
    try:
        assert len(reopened.records) == 8
        assert not empty.primary_label.isEnabled()
        assert not empty.previous_button.isEnabled()
        assert not empty.next_button.isEnabled()
        empty.navigate(-1)
        empty.navigate(1)
        assert empty.current() is None
        empty.set_label(0)
        empty.discard()
    finally:
        reopened.close()
        empty.close()


def test_accept_all_displayed_keeps_automatic_piece_labels(
    application, tmp_path,
):
    dataset = VisionDataset.create(tmp_path / "accept-displayed")
    occupancy = oriented_sample("occupancy", 0)
    hand = oriented_sample("hand", 0)
    identifiers = dataset.save(
        [
            VisionSample(
                "occupancy",
                "empty",
                occupancy.images,
                {
                    "piece_colour": "none",
                    "piece_type": "none",
                    "edge_case_candidate": True,
                },
                "displayed",
            ),
            VisionSample(
                "occupancy",
                "occupied",
                occupancy.images,
                {"piece_colour": "white", "piece_type": "pawn"},
                "filtered-out",
            ),
            VisionSample(
                "occupancy",
                "unknown",
                occupancy.images,
                {"edge_case_candidate": True},
                "unknown",
            ),
            VisionSample(
                "hand",
                "clear",
                hand.images,
                {"edge_case_candidate": True},
                "hand",
            ),
        ],
        20_000_000,
    )
    dialog = VisionReviewDialog(dataset=dataset)
    try:
        dialog.kind.setCurrentIndex(1)
        dialog.label_filter.setCurrentText("Edge cases")
        assert [item.sample_id for item in dialog.records] == [
            identifiers[0],
            identifiers[2],
        ]
        assert dialog.accept_all_button.isEnabled()

        dialog.accept_all_button.click()

        records = {
            item.sample_id: item for item in dataset.records()
        }
        assert records[identifiers[0]].label == "empty"
        assert records[identifiers[0]].reviewed
        assert records[identifiers[1]].label == "occupied"
        assert not records[identifiers[1]].reviewed
        assert records[identifiers[2]].label == "unknown"
        assert not records[identifiers[2]].reviewed
        assert not records[identifiers[3]].reviewed
        assert dialog.status.text() == (
            "Accepted 1 displayed piece observation(s)."
        )
        assert not dialog.accept_all_button.isEnabled()
    finally:
        dialog.close()


def test_disabled_observers_do_not_access_gameplay_state():
    window = SimpleNamespace()
    vision_hand_observation(window, True)
    vision_discontinuity(window, "test")
    assert vars(window) == {}


@pytest.mark.parametrize(
    "mode, has_lichess",
    [("diagnostic", False), ("offline-game", False), ("offline-game", True)],
)
def test_hand_capture_works_in_all_modes(
    application, monkeypatch, mode, has_lichess,
):
    window = QMainWindow()
    tools = install_vision_tools(window)
    window._vision_tools = tools
    frame = np.full((300, 300, 3), 80, np.uint8)
    grid = np.zeros((9, 9, 2), np.float32)
    grid[:, :, 0] = np.linspace(50, 250, 9)[None, :]
    grid[:, :, 1] = np.linspace(50, 250, 9)[:, None]
    window._alignment_monitor = SimpleNamespace(output_mode="black")
    window._lichess_game_controller = (
        SimpleNamespace(game_id="game123") if has_lichess else None
    )
    window._game_mode = mode
    window._legal_game = SimpleNamespace()
    window._piece_synchronizer = SimpleNamespace()
    window._board_quarter_turns = 0
    window._board_edge_hand_gate = SimpleNamespace(released=False)
    monkeypatch.setattr(tools, "live_source", lambda: (frame, grid))
    hand_calls = []
    tools.collector = SimpleNamespace(active=True)
    tools.hand_collector = SimpleNamespace(
        active=True,
        hand=lambda item: hand_calls.append(item),
    )
    tools.collecting = True
    try:
        vision_hand_observation(window, True)
        vision_hand_observation(window, False)
        assert [item.crossing for item in hand_calls] == [True, False]
        assert all(item.turns == 0 for item in hand_calls)
        assert all(np.array_equal(item.frame, frame) for item in hand_calls)
        assert all(np.array_equal(item.grid, grid) for item in hand_calls)
    finally:
        window.close()


def test_user_selection_saves_immediately_without_save_button_or_advancing(
    application, dataset,
):
    dialog = VisionReviewDialog(dataset=dataset)
    try:
        dialog.kind.setCurrentIndex(1)
        dialog.show()
        application.processEvents()
        identifier = dialog.current().sample_id
        dialog.primary_label.setFocus()
        QTest.keyClick(dialog.primary_label, Qt.Key.Key_Up)
        stored = next(item for item in dataset.records() if item.sample_id == identifier)
        assert stored.label == "occupied"
        assert dialog.current().sample_id == identifier
        assert not any("Save" in button.text() for button in dialog.findChildren(QPushButton))
        QTest.keyClick(dialog, Qt.Key.Key_Return)
        application.processEvents()
        assert dialog.current().sample_id == identifier
        assert dialog.isVisible()
    finally:
        dialog.close()


@pytest.mark.parametrize(
    ("key", "colour"),
    ((Qt.Key.Key_W, "white"), (Qt.Key.Key_B, "black")),
)
def test_colour_shortcuts_commit_occupied_and_advance(
    application,
    dataset,
    key,
    colour,
):
    dialog = VisionReviewDialog(dataset=dataset)
    try:
        dialog.kind.setCurrentIndex(1)
        dialog.show()
        application.processEvents()
        identifier = dialog.current().sample_id

        QTest.keyClick(dialog, key)
        application.processEvents()
        stored = next(
            item for item in dataset.records()
            if item.sample_id == identifier
        )
        assert stored.reviewed
        assert stored.label == "occupied"
        assert stored.metadata["piece_colour"] == colour
        assert dialog.current().sample_id != identifier
    finally:
        dialog.close()


def test_dropdowns_save_consistent_labels_and_navigation_preserves_them(application, dataset):
    dialog = VisionReviewDialog(dataset=dataset)
    try:
        dialog.kind.setCurrentIndex(1)
        identifier = dialog.current().sample_id
        choose(dialog.piece_colour, "white")
        stored = dataset.records()[0]
        assert stored.reviewed
        assert stored.label == "occupied"
        assert stored.metadata["piece_colour"] == "white"
        dialog.navigate(1)
        dialog.navigate(-1)
        assert dialog.primary_label.currentData() == "occupied"
        assert dialog.piece_colour.currentText() == "white"
        choose(dialog.piece_colour, "black")
        stored = next(item for item in dataset.records() if item.sample_id == identifier)
        assert stored.label == "occupied"
        assert stored.metadata["piece_colour"] == "black"
        assert stored.metadata["piece_colour_source"] == "reviewer"
        assert dialog.piece_colour.currentText() == "black"
        assert dialog.current().sample_id == identifier
        choose(dialog.piece_colour, "none")
        assert dataset.records()[0].label == "empty"
        choose(dialog.primary_label, "occupied")
        assert dataset.records()[0].metadata["piece_colour"] == "black"
        choose(dialog.piece_colour, "unknown")
        assert dataset.records()[0].label == "occupied"
        choose(dialog.primary_label, "unknown")
        assert dataset.records()[0].label == "unknown"
        assert dataset.records()[0].metadata["piece_colour"] == "unknown"
    finally:
        dialog.close()


@pytest.mark.parametrize("colour", ["white", "black"])
def test_empty_occupied_remembers_colour_and_type_only_until_another_picture(
    application, dataset, tmp_path, colour,
):
    source = dataset.records()[0]
    labelled = VisionDataset.create(tmp_path / "colours")
    labelled.save([VisionSample(
        "occupancy", "occupied", dataset.images(source.sample_id),
        {"piece_colour": colour, "piece_type": "knight"}, "colours",
    ), VisionSample(
        "occupancy", "empty", dataset.images(source.sample_id),
        {"piece_colour": "none", "piece_type": "none"}, "colours",
    )], 20_000_000)
    dialog = VisionReviewDialog(dataset=labelled)
    try:
        choose(dialog.primary_label, "empty")
        stored = labelled.records()[0]
        assert stored.label == "empty" and stored.metadata["piece_colour"] == "none"
        assert stored.metadata["piece_type"] == "none"
        choose(dialog.primary_label, "occupied")
        stored = labelled.records()[0]
        assert stored.label == "occupied" and stored.metadata["piece_colour"] == colour
        assert stored.metadata["piece_type"] == "knight"
        choose(dialog.primary_label, "empty")
        dialog.navigate(1)
        choose(dialog.primary_label, "occupied")
        assert labelled.records()[1].metadata["piece_colour"] == "unknown"
        assert labelled.records()[1].metadata["piece_type"] == "unknown"
        dialog.navigate(-1)
        choose(dialog.primary_label, "occupied")
        assert labelled.records()[0].metadata["piece_colour"] == "unknown"
        assert labelled.records()[0].metadata["piece_type"] == "unknown"
        choose(dialog.piece_colour, colour)
        choose(dialog.piece_type, "rook")
        choose(dialog.primary_label, "empty")
    finally:
        dialog.close()
    reopened = VisionReviewDialog(dataset=labelled)
    try:
        choose(reopened.primary_label, "occupied")
        assert labelled.records()[0].metadata["piece_colour"] == "unknown"
        assert labelled.records()[0].metadata["piece_type"] == "unknown"
    finally:
        reopened.close()


def test_piece_type_edits_save_immediately_and_keep_output_labels_consistent(application, dataset):
    dialog = VisionReviewDialog(dataset=dataset)
    try:
        identifier = dialog.current().sample_id
        before = dataset.records()
        assert dialog.piece_type.currentText() == "unknown"
        assert dataset.records() == before
        choose(dialog.piece_type, "king")
        assert dialog.current().label == "occupied"
        assert dialog.current().metadata["piece_type"] == "king"
        choose(dialog.piece_colour, "white")
        choose(dialog.piece_type, "none")
        assert dialog.current().label == "empty"
        assert dialog.piece_colour.currentText() == "none"
        choose(dialog.piece_type, "pawn")
        assert dialog.current().label == "occupied"
        assert dialog.piece_colour.currentText() == "white"
        choose(dialog.primary_label, "unknown")
        assert dialog.piece_type.currentText() == "unknown"
        assert dialog.piece_colour.currentText() == "unknown"
        assert dialog.current().sample_id == identifier
        assert dataset.records()[1:] == before[1:]
    finally:
        dialog.close()


def test_square_colour_saves_immediately_without_reviewing_outputs_and_restores_on_failure(
    application, dataset, monkeypatch,
):
    dialog = VisionReviewDialog(dataset=dataset)
    try:
        identifier = dialog.current().sample_id
        before = dataset.records()[0]
        choose(dialog.square_colour, "dark")
        stored = dataset.records()[0]
        assert stored.metadata["square_colour"] == "dark"
        assert stored.metadata["input_sources"]["square_colour"] == "reviewer"
        assert dialog.current().sample_id == identifier
        assert stored.label == before.label and stored.reviewed == before.reviewed
        before_failure = dataset.records()

        def fail(*args):
            raise OSError("Drive disconnected")

        monkeypatch.setattr(dataset, "review_input", fail)
        choose(dialog.square_colour, "light")
        assert dialog.square_colour.currentText() == "dark"
        assert "Drive disconnected" in dialog.status.text()
        assert dataset.records() == before_failure
    finally:
        dialog.close()


def test_invalid_saved_square_colour_can_be_corrected(application, dataset, tmp_path):
    source = dataset.records()[0]
    invalid = VisionDataset.create(tmp_path / "invalid-input")
    invalid.save([VisionSample(
        "occupancy", "unknown", dataset.images(source.sample_id),
        {"square_colour": "incorrect-value"}, "invalid-input",
    )], 20_000_000)
    dialog = VisionReviewDialog(dataset=invalid)
    try:
        assert dialog.square_colour.isEnabled()
        assert "Invalid saved square colour" in dialog.status.text()
        choose(dialog.square_colour, "light")
        stored = invalid.records()[0]
        assert stored.metadata["square_colour"] == "light"
        assert stored.metadata["input_revisions"][0]["previous"] == "incorrect-value"
        assert not stored.reviewed
    finally:
        dialog.close()


@pytest.mark.parametrize("kind", [1, 2])
def test_review_labels_fit_without_scrolling_and_details_are_separate(
    application, dataset, kind,
):
    dialog = VisionReviewDialog(dataset=dataset)
    try:
        dialog.kind.setCurrentIndex(kind)
        if kind == 1:
            dialog.index = next(
                index for index, item in enumerate(dialog.records)
                if item.metadata["physical_square"] == [0, 0]
            )
            dialog.display()
        dialog.resize(960, 640)
        dialog.show()
        application.processEvents()
        assert dialog.size().width() == 960
        assert dialog.size().height() == 640
        for field in (
            dialog.output_group, dialog.observation_group, dialog.after_caption,
            dialog.picture_scrollbar, dialog.primary_label, dialog.primary_label_title,
            dialog.description, dialog.status,
            *((dialog.input_group, dialog.square_colour)
              if kind == 1 else ()),
        ):
            bounds = QRect(field.mapTo(dialog, QPoint()), field.size())
            assert field.isVisible()
            assert dialog.rect().contains(bounds)
        assert dialog.piece_colour.isEnabled() == (kind == 1)
        assert dialog.piece_colour.isVisible() == (kind == 1)
        assert dialog.piece_type.isEnabled() == (kind == 1)
        assert not dialog.piece_type.isVisible()
        assert dialog.square_colour.isVisible() == (kind == 1)
        assert dialog.input_group.isVisible() == (kind == 1)
        assert "Images:" not in [label.text() for label in dialog.findChildren(QLabel)]
        assert dialog.primary_label_title.text() == (
            "Piece present:" if kind == 1 else "Current obstruction:"
        )
        assert not dialog.before_panel.isVisible()
        layout = dialog.layout()
        assert (
            layout.indexOf(dialog.picture_scrollbar)
            == layout.indexOf(dialog.observation_group) + 1
        )
        assert dialog.after_caption.text().startswith(
            "Square image" if kind == 1 else "Current observation"
        )
        assert not dialog.findChildren(QPlainTextEdit)
        if kind == 1:
            assert dialog.square_colour.currentText() == "unknown"
        for image in (dialog.before, dialog.after):
            pixmap = image.pixmap()
            if pixmap is not None and not pixmap.isNull():
                assert pixmap.width() <= image.width()
                assert pixmap.height() <= image.height()
        dialog.show_details()
        application.processEvents()
        details = dialog.findChild(QPlainTextEdit)
        assert details is not None and details.isReadOnly()
        assert details.window() is not dialog
        assert "camera_grid" in details.toPlainText()
        for child in dialog.findChildren(QDialog):
            child.close()
    finally:
        dialog.close()


@pytest.mark.parametrize("kind", [1, 2])
def test_navigation_and_saving_stop_at_filtered_boundaries(application, dataset, kind):
    dialog = VisionReviewDialog(dataset=dataset)
    try:
        dialog.kind.setCurrentIndex(kind)
        dialog.index = 0
        dialog.display()
        dialog.show()
        application.processEvents()
        first = dialog.current().sample_id
        assert not dialog.previous_button.isEnabled()
        assert not dialog.first_button.isEnabled()
        assert dialog.next_button.isEnabled()
        assert dialog.picture_scrollbar.minimum() == 0
        assert dialog.picture_scrollbar.maximum() == len(dialog.records) - 1
        assert dialog.picture_scrollbar.value() == 0
        last_by_scrollbar = dialog.records[-1].sample_id
        dialog.picture_scrollbar.setValue(dialog.picture_scrollbar.maximum())
        assert dialog.current().sample_id == last_by_scrollbar
        assert dialog.first_button.isEnabled()
        dialog.first_button.click()
        assert dialog.current().sample_id == first
        assert dialog.picture_scrollbar.value() == 0
        label = "occupied" if kind == 1 else "crossing"
        choose(dialog.primary_label, label)
        dialog.navigate(-1)
        QTest.keyClick(dialog, Qt.Key.Key_Left)
        assert dialog.current().sample_id == first
        assert dialog.primary_label.currentData() == label
        dialog.navigate(len(dialog.records))
        last = dialog.current().sample_id
        assert dialog.previous_button.isEnabled()
        assert not dialog.next_button.isEnabled()
        choose(dialog.primary_label, label)
        dialog.navigate(1)
        QTest.keyClick(dialog, Qt.Key.Key_Right)
        assert dialog.current().sample_id == last
        assert dialog.primary_label.currentData() == label
        assert dialog.current().sample_id == last
        stored = next(item for item in dataset.records() if item.sample_id == last)
        assert stored.label == label
        assert stored.reviewed
        dialog.discard()
        assert dialog.index == len(dialog.records) - 1
        assert not dialog.next_button.isEnabled()
    finally:
        dialog.close()


def test_single_example_can_save_without_navigation(application, dataset, tmp_path):
    source = next(item for item in dataset.records() if item.kind == "occupancy")
    single = VisionDataset.create(tmp_path / "single")
    single.save([VisionSample(
        "occupancy", "unknown", dataset.images(source.sample_id), {}, "single", True,
    )], 20_000_000)
    dialog = VisionReviewDialog(dataset=single)
    try:
        identifier = dialog.current().sample_id
        assert not dialog.previous_button.isEnabled()
        assert not dialog.next_button.isEnabled()
        choose(dialog.primary_label, "occupied")
        assert dialog.current().sample_id == identifier
        assert single.records()[0].label == "occupied"
        assert not dialog.previous_button.isEnabled()
        assert not dialog.next_button.isEnabled()
    finally:
        dialog.close()


def test_stored_inputs_and_targets_are_grouped_without_exposing_audit_fields(
    application, dataset, tmp_path,
):
    source = next(item for item in dataset.records() if item.kind == "occupancy")
    labelled = VisionDataset.create(tmp_path / "labelled")
    labelled.save([VisionSample(
        "occupancy", "occupied", dataset.images(source.sample_id),
        {"square_colour": "dark", "physical_square": [0, 7],
         "piece_colour": "black", "piece_colour_source": "logical-position",
         "projector_state": "black"},
        "labelled", True,
    )], 20_000_000)
    dialog = VisionReviewDialog(dataset=labelled)
    try:
        assert dialog.input_group.isAncestorOf(dialog.square_colour)
        assert dialog.input_group.findChildren(QComboBox) == [dialog.square_colour]
        assert dialog.output_group.isAncestorOf(dialog.primary_label)
        assert dialog.output_group.isAncestorOf(dialog.piece_colour)
        assert dialog.output_group.isAncestorOf(dialog.piece_type)
        assert dialog.primary_label.currentData() == "occupied"
        assert dialog.piece_colour.currentText() == "black"
        assert dialog.square_colour.currentText() == "dark"
        main_texts = [label.text() for label in dialog.findChildren(QLabel)]
        assert "Colour source:" not in main_texts
        assert "Projector state:" not in main_texts
        dialog.show_details()
        details = dialog.findChild(QPlainTextEdit).toPlainText()
        assert '"piece_colour_source": "logical-position"' in details
        assert '"projector_state": "black"' in details
        assert not labelled.records()[0].reviewed
        for child in dialog.findChildren(QDialog):
            child.close()
    finally:
        dialog.close()


def test_hand_captions_and_navigation_follow_current_images(
    application, tmp_path,
):
    dataset = VisionDataset.create(tmp_path / "current")
    samples = []
    mask = np.full((48, 48), 255, np.uint8)
    for current_colour in (80, 160, 180):
        samples.append(VisionSample(
            "hand", "unknown",
            {"current": np.full((48, 48, 3), current_colour, np.uint8),
             "current_valid": mask},
            {}, "current", True,
        ))
    identifiers = dataset.save(samples, 1_000_000)
    dialog = VisionReviewDialog(dataset=dataset)
    try:
        for index, current_colour in enumerate((80, 160, 180)):
            assert dialog.current().sample_id == identifiers[index]
            assert dialog.after.original.toImage().pixelColor(0, 0).red() == current_colour
            assert dialog.after_caption.text() == "Current observation"
            assert f"Observation {index + 1} of 3" in dialog.observation_group.title()
            dialog.navigate(1)
        assert dialog.current().sample_id == identifiers[-1]
    finally:
        dialog.close()


def test_review_save_failure_restores_stored_labels_and_allows_retry(
    application, dataset, monkeypatch,
):
    dialog = VisionReviewDialog(dataset=dataset)
    try:
        dialog.kind.setCurrentIndex(1)
        identifier = dialog.current().sample_id
        choose(dialog.piece_colour, "white")
        choose(dialog.piece_type, "king")
        review = dataset.review
        before = dataset.records()

        def fail(*args, **kwargs):
            raise OSError("Drive disconnected")

        monkeypatch.setattr(dataset, "review", fail)
        choose(dialog.primary_label, "empty")
        assert dialog.current().sample_id == identifier
        assert dialog.primary_label.currentData() == "occupied"
        assert dialog.piece_colour.currentText() == "white"
        assert dialog.piece_type.currentText() == "king"
        assert "Drive disconnected" in dialog.status.text()
        assert dataset.records() == before
        monkeypatch.setattr(dataset, "review", review)
        choose(dialog.primary_label, "empty")
        assert dataset.records()[0].label == "empty"
        assert dataset.records()[0].metadata["piece_colour"] == "none"
        assert dataset.records()[0].metadata["piece_type"] == "none"
        choose(dialog.primary_label, "occupied")
        assert dataset.records()[0].metadata["piece_colour"] == "white"
        assert dataset.records()[0].metadata["piece_type"] == "king"
    finally:
        dialog.close()


@pytest.mark.parametrize("missing_edge", [False, True])
def test_hand_coverage_warning_ignores_masked_centre(
    application, dataset, tmp_path, missing_edge,
):
    hand = next(item for item in dataset.records() if item.kind == "hand")
    images = dataset.images(hand.sample_id)
    for role in ("current_valid",):
        mask = images[role]
        height, width = mask.shape
        mask[:] = 255
        mask[height // 4:3 * height // 4, width // 4:3 * width // 4] = 0
    if missing_edge:
        images["current_valid"][0, 0] = 0
    isolated = VisionDataset.create(tmp_path / "coverage")
    isolated.save([VisionSample("hand", "clear", images, {}, "coverage")], 20_000_000)
    dialog = VisionReviewDialog(dataset=isolated)
    try:
        assert bool(dialog.coverage_warning.text()) == missing_edge
    finally:
        dialog.close()


def test_fixed_detection_folders_and_embedded_labelling(
    application, monkeypatch,
):
    window = QMainWindow()
    tools = install_vision_tools(window)
    dialog = VisionDataDialog(tools)
    try:
        assert tools.dataset.path.parent.name == "piece-detection"
        assert tools.hand_dataset.path.parent.name == "hand-detection"
        assert tools.dataset.path.parent.parent.name == "vision-data"
        assert tools.hand_dataset.path.parent.parent.name == "vision-data"
        assert tools.reviewer is dialog.embedded_review
        assert not dialog.embedded_review.isWindow()
        assert dialog.embedded_review.date_filter.currentText() == "Today"
        assert (
            dialog.embedded_review.label_filter.currentText()
            == "Unlabelled"
        )
        filters = dialog.embedded_review.filter_layout
        assert filters.indexOf(dialog.review_target) < filters.indexOf(
            dialog.embedded_review.date_filter
        ) < filters.indexOf(dialog.embedded_review.label_filter)
        assert "Label:" not in [
            label.text() for label in dialog.findChildren(QLabel)
        ]
        assert dialog.recording_button.text() == "Start recording"
        assert not hasattr(dialog, "recording_status")
        assert dialog.collection_target.currentData() == "piece"
        assert tools.collector is None
        assert tools.hand_collector is None
        assert not tools.collecting
        start = MagicMock()
        monkeypatch.setattr(tools, "start", start)
        dialog.recording_button.click()
        assert start.call_args.kwargs["target"] == "piece"
        assert dialog.review_target.currentText() == "Piece detection"
    finally:
        dialog.preview_timer.stop()
        dialog.close()
        window.close()


def test_vision_data_dialog_restores_all_visible_choices(application):
    first_window = QMainWindow()
    first_tools = install_vision_tools(first_window)
    first = VisionDataDialog(first_tools)
    try:
        first.collection_target.setCurrentIndex(
            first.collection_target.findData("both")
        )
        first.quota.setValue(37)
        first.review_target.setCurrentIndex(1)
        first.embedded_review.date_filter.setCurrentIndex(1)
        first.embedded_review.label_filter.setCurrentIndex(2)
    finally:
        first.preview_timer.stop()
        first.close()
        first_window.close()

    second_window = QMainWindow()
    second_tools = install_vision_tools(second_window)
    second = VisionDataDialog(second_tools)
    try:
        assert second.collection_target.currentData() == "both"
        assert second.quota.value() == 37
        assert second.review_target.currentText() == "Piece detection"
        assert second.embedded_review.date_filter.currentText() == "All dates"
        assert second.embedded_review.label_filter.currentText() == "All labels"
        assert not second_tools.collecting
    finally:
        second.preview_timer.stop()
        second.close()
        second_window.close()


def test_occupancy_retraining_runs_asynchronously_and_reports_results(
    application,
    monkeypatch,
):
    created = []

    class FakeProcess(QObject):
        ProcessChannelMode = QProcess.ProcessChannelMode
        ProcessError = QProcess.ProcessError
        ExitStatus = QProcess.ExitStatus
        readyReadStandardOutput = Signal()
        started = Signal()
        errorOccurred = Signal(object)
        finished = Signal(int, object)

        def __init__(self, parent=None):
            super().__init__(parent)
            self.arguments = None
            self.directory = None
            self.output = b""
            created.append(self)

        def setWorkingDirectory(self, value):
            self.directory = value

        def setProcessChannelMode(self, value):
            self.channel_mode = value

        def start(self, program, arguments):
            self.arguments = (program, arguments)
            self.started.emit()

        def readAllStandardOutput(self):
            result, self.output = self.output, b""
            return result

        def errorString(self):
            return "fake process error"

        def terminate(self):
            pass

        def waitForFinished(self, _milliseconds):
            return True

        def kill(self):
            pass

    monkeypatch.setattr(
        "src.chess_camera.vision_tools.QProcess",
        FakeProcess,
    )
    window = QMainWindow()
    diagnostics = window.menuBar().addMenu("Diagnostics")
    tools = install_vision_tools(window, diagnostics)
    try:
        assert tools.occupancy_training_action is not None
        assert tools.hand_training_action is not None
        assert tools.piece_colour_training_action is not None
        tools.collecting = True
        tools.retrain_occupancy_ai()
        assert created == []
        assert "Stop vision-data collection" in window.statusBar().currentMessage()
        tools.collecting = False

        assert tools.occupancy_ai_action is not None
        tools.occupancy_ai_action.blockSignals(True)
        tools.occupancy_ai_action.setChecked(True)
        tools.occupancy_ai_action.blockSignals(False)
        tools.occupancy_ai_model = MagicMock()
        tools.retrain_occupancy_ai()
        assert created == []
        assert "Disable the Occupancy AI live test" in (
            window.statusBar().currentMessage()
        )
        tools.occupancy_ai_model = None
        tools.occupancy_ai_action.blockSignals(True)
        tools.occupancy_ai_action.setChecked(False)
        tools.occupancy_ai_action.blockSignals(False)

        tools.occupancy_training_action.trigger()
        process = created[-1]
        assert process.arguments == (
            sys.executable,
            ["-u", "-m", "scripts.train_occupancy_detector"],
        )
        assert not tools.occupancy_training_action.isEnabled()
        assert tools.occupancy_training_dialog is not None
        assert tools.occupancy_training_dialog.isVisible()
        tools.retrain_occupancy_ai()
        assert created == [process]
        assert "already running" in window.statusBar().currentMessage()
        tools.retrain_piece_colour_ai()
        assert created == [process]
        assert "Wait for Occupancy AI retraining" in (
            window.statusBar().currentMessage()
        )

        process.output = b"epoch 01/40: loss=0.5000\n"
        process.readyReadStandardOutput.emit()
        assert "epoch 01/40" in tools.occupancy_training_dialog.output.toPlainText()
        process.finished.emit(0, QProcess.ExitStatus.NormalExit)
        assert tools.occupancy_training_process is None
        assert tools.occupancy_training_action.isEnabled()
        assert "completed successfully" in (
            tools.occupancy_training_dialog.status.text()
        )

        tools.occupancy_training_action.trigger()
        failed = created[-1]
        failed.finished.emit(3, QProcess.ExitStatus.CrashExit)
        assert "previous model was preserved" in (
            tools.occupancy_training_dialog.status.text()
        )

        assert tools.hand_ai_action is not None
        tools.hand_ai_action.blockSignals(True)
        tools.hand_ai_action.setChecked(True)
        tools.hand_ai_action.blockSignals(False)
        active_hand_model = MagicMock()
        tools.hand_ai_model = active_hand_model

        tools.hand_training_action.trigger()
        hand_process = created[-1]
        assert hand_process.arguments == (
            sys.executable,
            ["-u", "-m", "scripts.train_hand_detector"],
        )
        assert not tools.hand_training_action.isEnabled()
        assert tools.hand_training_dialog is not None
        assert tools.hand_training_dialog.isVisible()
        tools.retrain_hand_ai()
        assert created[-1] is hand_process
        assert "already running" in window.statusBar().currentMessage()

        hand_process.output = b"epoch 01/50: loss=0.4000\n"
        hand_process.readyReadStandardOutput.emit()
        assert "epoch 01/50" in (
            tools.hand_training_dialog.output.toPlainText()
        )
        hand_process.finished.emit(0, QProcess.ExitStatus.NormalExit)
        assert tools.hand_training_process is None
        assert tools.hand_training_action.isEnabled()
        assert tools.hand_ai_action.isChecked()
        assert tools.hand_ai_model is active_hand_model
        assert "completed successfully" in (
            tools.hand_training_dialog.status.text()
        )

        tools.hand_ai_action.blockSignals(True)
        tools.hand_ai_action.setChecked(False)
        tools.hand_ai_action.blockSignals(False)
        tools.hand_ai_model = None
        tools.piece_colour_training_action.trigger()
        piece_colour_process = created[-1]
        assert piece_colour_process.arguments == (
            sys.executable,
            ["-u", "-m", "scripts.train_piece_colour_detector"],
        )
        assert not tools.piece_colour_training_action.isEnabled()
        assert tools.piece_colour_training_dialog is not None
        assert tools.piece_colour_training_dialog.isVisible()
        tools.retrain_piece_colour_ai()
        assert created[-1] is piece_colour_process
        assert "already running" in window.statusBar().currentMessage()

        piece_colour_process.output = b"epoch 01/40: loss=0.3000\n"
        piece_colour_process.readyReadStandardOutput.emit()
        assert "epoch 01/40" in (
            tools.piece_colour_training_dialog.output.toPlainText()
        )
        piece_colour_process.finished.emit(
            0,
            QProcess.ExitStatus.NormalExit,
        )
        assert tools.piece_colour_training_process is None
        assert tools.piece_colour_training_action.isEnabled()
        assert "completed successfully" in (
            tools.piece_colour_training_dialog.status.text()
        )
    finally:
        tools.cancel_piece_colour_training()
        tools.cancel_hand_training()
        tools.cancel_occupancy_training()
        if tools.piece_colour_training_dialog is not None:
            tools.piece_colour_training_dialog.close()
        if tools.hand_training_dialog is not None:
            tools.hand_training_dialog.close()
        if tools.occupancy_training_dialog is not None:
            tools.occupancy_training_dialog.close()
        window.close()


def test_embedded_labelling_defaults_to_latest_unlabelled_image_today(
    application,
):
    window = QMainWindow()
    tools = install_vision_tools(window)
    first = oriented_sample("hand", 0)
    second = oriented_sample("hand", 0)
    second.images["current"] = np.full_like(second.images["current"], 160)
    second.metadata["edge_case_candidate"] = True
    identifiers = tools.hand_dataset.save(
        [first, second],
        20_000_000,
    )
    tools.hand_dataset.review(identifiers[0], "clear")
    dialog = VisionDataDialog(tools)
    try:
        review = dialog.embedded_review
        assert [item.sample_id for item in review.records] == [
            identifiers[1]
        ]
        assert review.current().sample_id == identifiers[1]
        assert review.after.original.toImage().pixelColor(0, 0).red() == 160

        review.label_filter.setCurrentText("All labels")

        assert [item.sample_id for item in review.records] == identifiers
        review.label_filter.setCurrentText("Edge cases")
        assert [item.sample_id for item in review.records] == [
            identifiers[1]
        ]
    finally:
        dialog.close()
        window.close()


def test_numbered_hand_shortcut_saves_and_advances(application, tmp_path):
    dataset = VisionDataset.create(tmp_path / "shortcuts")
    identifiers = dataset.save(
        [oriented_sample("hand", 0), oriented_sample("hand", 0)],
        20_000_000,
    )
    dialog = VisionReviewDialog(dataset=dataset)
    try:
        dialog.kind.setCurrentIndex(2)
        dialog.index = 0
        dialog.display()
        dialog.show()
        application.processEvents()
        assert [
            dialog.primary_label.itemText(index)
            for index in range(dialog.primary_label.count())
        ] == ["1: clear", "2: crossed", "3: unknown"]
        assert dialog.current().sample_id == identifiers[0]

        QTest.keyClick(dialog, Qt.Key.Key_2)

        stored = {
            item.sample_id: item for item in dataset.records()
        }
        assert stored[identifiers[0]].label == "crossing"
        assert dialog.current().sample_id == identifiers[1]
    finally:
        dialog.close()


@pytest.mark.parametrize(
    ("kind", "kind_index"),
    [("hand", 2), ("occupancy", 1)],
)
def test_lowercase_d_discards_hand_and_occupancy_observations(
    application,
    tmp_path,
    kind,
    kind_index,
):
    dataset = VisionDataset.create(tmp_path / f"discard-{kind}")
    identifiers = dataset.save(
        [oriented_sample(kind, 0), oriented_sample(kind, 0)],
        20_000_000,
    )
    dialog = VisionReviewDialog(dataset=dataset)
    try:
        dialog.kind.setCurrentIndex(kind_index)
        dialog.index = 0
        dialog.display()
        dialog.show()
        application.processEvents()

        QTest.keyClick(dialog, Qt.Key.Key_D)

        assert [item.sample_id for item in dataset.records()] == [
            identifiers[1]
        ]
        assert dialog.current().sample_id == identifiers[1]
    finally:
        dialog.close()


def test_recording_uses_one_coloured_toggle_and_captures_immediately(
    application, tmp_path, monkeypatch,
):
    window = QMainWindow()
    tools = install_vision_tools(window)
    frame = np.full((400, 400, 3), 80, np.uint8)
    grid = np.zeros((9, 9, 2), np.float32)
    grid[:, :, 0] = np.linspace(100, 300, 9)[None, :]
    grid[:, :, 1] = np.linspace(100, 300, 9)[:, None]
    monkeypatch.setattr(tools, "live_source", lambda: (frame, grid))
    tools.hand_dataset = VisionDataset.create(tmp_path / "hand-recording")
    dialog = VisionDataDialog(tools)
    try:
        dialog.collection_target.setCurrentText("Hand detection")
        dialog.recording_button.click()
        assert tools.collecting
        assert (
            dialog.recording_button.text()
            == "Stop hand detection recording"
        )
        assert not dialog.collection_target.isEnabled()
        assert "#b71c1c" in dialog.recording_button.styleSheet()
        assert tools.hand_capture_timer.isActive()
        assert tools.hand_capture_timer.interval() == 1000
        deadline = monotonic() + 3
        while not tools.hand_dataset.records() and monotonic() < deadline:
            QTest.qWait(20)
        records = tools.hand_dataset.records()
        assert len(records) == 1
        assert records[0].label == "unknown"
        assert records[0].metadata["projector_state"] == "unknown"
        QTest.qWait(1100)
        assert len(tools.hand_dataset.records()) == 1

        dialog.recording_button.click()
        assert not tools.collecting
        assert dialog.recording_button.text() == "Start recording"
        assert not dialog.recording_button.styleSheet()
        assert not tools.hand_capture_timer.isActive()
    finally:
        tools.pause()
        for collector in tools.collectors:
            collector.close(wait=True)
        dialog.close()
        window.close()


def test_hand_ai_percentage_test_projects_integer_until_disabled(
    application, monkeypatch,
):
    window = QMainWindow()
    window._projector_window = SimpleNamespace(
        set_hand_ai_percentage=MagicMock()
    )
    diagnostics = window.menuBar().addMenu("Diagnostics")
    tools = install_vision_tools(window, diagnostics)
    frame = np.full((400, 400, 3), 80, np.uint8)
    grid = np.zeros((9, 9, 2), np.float32)
    grid[:, :, 0] = np.linspace(100, 300, 9)[None, :]
    grid[:, :, 1] = np.linspace(100, 300, 9)[:, None]
    monkeypatch.setattr(tools, "live_source", lambda: (frame, grid))
    probabilities = iter((0.7, 0.8, 0.2, 0.9))

    class Model:
        threshold = 0.6

        def predict(self, image, valid):
            return next(probabilities)

        def is_edge_case(self, probability, *, threshold=None):
            return False

    monkeypatch.setattr(
        "src.chess_camera.vision_tools.HandAiModel",
        lambda: Model(),
    )
    try:
        assert tools.hand_ai_action is not None
        tools.hand_ai_action.setChecked(True)
        assert tools.hand_ai_timer.isActive()
        for _ in range(4):
            tools.hand_ai_test_tick()
        assert (
            window._projector_window.set_hand_ai_percentage.call_args_list
            == [
                call(70, crossing=True),
                call(80, crossing=True),
                call(20, crossing=False),
                call(90, crossing=True),
            ]
        )
        tools.hand_ai_action.setChecked(False)
        assert not tools.hand_ai_timer.isActive()
        assert tools.hand_ai_model is None
        assert (
            window._projector_window.set_hand_ai_percentage.call_args_list[-1]
            == call(None)
        )
    finally:
        tools.set_hand_ai_test_mode(False)
        window.close()


def test_occupancy_ai_live_test_refreshes_after_hand_departure(
    application, tmp_path, monkeypatch,
):
    window = QMainWindow()
    diagnostics = window.menuBar().addMenu("Diagnostics")
    tools = install_vision_tools(window, diagnostics)
    tools.dataset = VisionDataset.create(tmp_path / "piece")
    frame = np.full((400, 400, 3), 80, np.uint8)
    grid = np.zeros((9, 9, 2), np.float32)
    grid[:, :, 0] = np.linspace(100, 300, 9)[None, :]
    grid[:, :, 1] = np.linspace(100, 300, 9)[:, None]
    window._alignment_monitor = SimpleNamespace(
        output_mode="paused",
        set_paused=MagicMock(),
        set_black=MagicMock(),
    )
    window._projector_window = SimpleNamespace(
        output_mode="black",
        set_occupancy_ai_results=MagicMock(),
        set_piece_colour_ai_results=MagicMock(),
        set_hand_ai_percentage=MagicMock(),
    )
    window._reference_move_tracker = SimpleNamespace(
        reset_activity=MagicMock(),
    )
    window._board_widget = SimpleNamespace(
        set_pieces=MagicMock(),
        set_occupied_squares=MagicMock(),
    )
    window._board_edge_hand_gate = SimpleNamespace(
        capture_baseline=MagicMock(),
    )
    window._piece_synchronizer = SimpleNamespace(
        position={(2, 3): "r"},
    )
    selector = QComboBox()
    selector.addItem("Board setup / diagnostic", "diagnostic")
    selector.addItem("Offline game", "offline-game")
    selector.setCurrentIndex(1)
    window._game_mode_selector = selector
    window._game_mode = "offline-game"
    window._board_illumination_percent = 60
    window._activate_board_setup_mode = lambda: setattr(
        window, "_game_mode", "diagnostic"
    )
    window._board_quarter_turns = 1
    window._open_projector = lambda: True
    monkeypatch.setattr(tools, "live_source", lambda: (frame, grid))
    monkeypatch.setattr(
        "src.chess_camera.vision_tools._OCCUPANCY_AI_SETTLE_MS",
        20,
    )

    class Model:
        threshold = 0.5
        model_digest = "test-model"

        def predict_batch(self, samples):
            assert len(samples) == 64
            occupied = window._piece_synchronizer.position
            return [
                0.9
                if (row, column) == (0, 0)
                or (row, column) in occupied
                else 0.1
                for row in range(8)
                for column in range(8)
            ]

    monkeypatch.setattr(
        "src.chess_camera.vision_tools.OccupancyAiModel",
        lambda: Model(),
    )

    class ColourModel:
        confidence_threshold = 0.8
        model_digest = "test-colour-model"

        def predict_batch(self, samples):
            return [0.9] * len(samples)

        def classify(self, probability):
            return "white" if probability >= 0.8 else "uncertain"

    monkeypatch.setattr(
        "src.chess_camera.vision_tools.PieceColourAiModel",
        lambda: ColourModel(),
    )
    try:
        assert tools.occupancy_ai_action is not None
        tools.occupancy_ai_action.setChecked(True)
        QTest.qWait(50)
        assert not tools.occupancy_ai_action.isChecked()
        assert "no post-clear" in window.statusBar().currentMessage()
        assert tools.dataset.records() == []

        window._alignment_monitor.set_paused.reset_mock()
        monkeypatch.setattr(
            tools,
            "live_source",
            lambda: (frame.copy(), grid),
        )
        tools.occupancy_ai_action.setChecked(True)
        assert selector.currentData() == "diagnostic"
        assert window._game_mode == "diagnostic"
        assert (
            window._projector_window.set_occupancy_ai_results
            .call_args_list[-1]
            == call(None)
        )
        QTest.qWait(50)

        results = (
            window._projector_window.set_occupancy_ai_results
            .call_args.args[0]
        )
        assert len(results) == 64
        assert results[0] == (0, 0, 90, True)
        assert results[19] == (2, 3, 90, True)
        window._board_widget.set_occupied_squares.assert_called_with(
            frozenset({(7, 0), (4, 2)})
        )
        assert "2/64 occupied" in window.statusBar().currentMessage()
        colour_results = (
            window._projector_window.set_piece_colour_ai_results
            .call_args.args[0]
        )
        assert colour_results == (
            (0, 0, 90, "white"),
            (2, 3, 90, "white"),
        )
        assert tools.occupancy_ai_last_capture is not None
        assert (
            tools.occupancy_ai_last_capture.board_illumination_percent
            == 60
        )
        assert tools.piece_colour_ai_last_capture is not None
        assert (
            tools.piece_colour_ai_last_capture.board_illumination_percent
            == 60
        )
        assert tools.dataset.records() == []
        assert tools.occupancy_ai_correction_action is not None
        assert tools.occupancy_ai_correction_action.isEnabled()
        window._alignment_monitor.set_paused.assert_called_once_with(
            "Occupancy AI live test"
        )
        result_call_count = (
            window._projector_window.set_occupancy_ai_results.call_count
        )
        QTest.qWait(100)
        assert (
            window._projector_window.set_occupancy_ai_results.call_count
            == result_call_count
        )

        window._piece_synchronizer.position = {(4, 5): "q"}
        tools.occupancy_ai_hand_observation(True)
        window._board_widget.set_pieces.assert_called_with({(4, 5): "q"})
        window._board_widget.set_occupied_squares.assert_called_with(
            frozenset({(4, 5)})
        )
        assert not tools.occupancy_ai_correction_action.isEnabled()
        assert (
            window._projector_window.set_occupancy_ai_results
            .call_args.args[0]
            is None
        )
        tools.occupancy_ai_hand_observation(False)
        QTest.qWait(50)
        refreshed = (
            window._projector_window.set_occupancy_ai_results
            .call_args.args[0]
        )
        assert refreshed[19] == (2, 3, 10, False)
        assert refreshed[37] == (4, 5, 90, True)
        window._board_widget.set_occupied_squares.assert_called_with(
            frozenset({(7, 0), (2, 4)})
        )
        assert tools.occupancy_ai_correction_action.isEnabled()
        records = tools.dataset.records()
        assert records == []

        QTest.qWait(100)
        assert tools.dataset.records() == []

        tools.occupancy_ai_action.setChecked(False)
        assert not tools.occupancy_ai_correction_action.isEnabled()
        tools.occupancy_ai_action.setChecked(True)
        QTest.qWait(50)
        assert tools.dataset.records() == []

        tools.occupancy_ai_action.setChecked(False)
        QTest.qWait(1050)
        assert (
            window._projector_window.set_occupancy_ai_results
            .call_args_list[-1]
            == call(None)
        )
        window._alignment_monitor.set_black.assert_called_once_with()
    finally:
        tools.set_occupancy_ai_test_mode(False)
        QTest.qWait(1050)
        window.close()


def test_live_occupancy_preview_shows_starting_pieces(application) -> None:
    window = QMainWindow()
    tools = install_vision_tools(window)
    window._board_quarter_turns = 1
    window._piece_synchronizer = SimpleNamespace(
        position={(4, 4): "P"},
    )
    window._board_widget = SimpleNamespace(
        set_pieces=MagicMock(),
        set_occupied_squares=MagicMock(),
    )
    physical_start = frozenset(
        rotate_square(row, column, 1)
        for row, column in starting_occupied_squares()
    )
    try:
        tools._set_physical_occupancy_preview(physical_start)

        window._board_widget.set_pieces.assert_called_with(
            standard_position()
        )
        window._board_widget.set_occupied_squares.assert_called_with(
            starting_occupied_squares()
        )

        tools._set_physical_occupancy_preview(None)
        window._board_widget.set_pieces.assert_called_with({(4, 4): "P"})
        window._board_widget.set_occupied_squares.assert_called_with(
            frozenset({(4, 4)})
        )
    finally:
        window.close()


def test_multiple_occupancy_ai_corrections_use_retained_frame(
    application, tmp_path,
):
    window = QMainWindow()
    diagnostics = window.menuBar().addMenu("Diagnostics")
    tools = install_vision_tools(window, diagnostics)
    tools.dataset = VisionDataset.create(tmp_path / "piece")
    frame = np.full((400, 400, 3), 80, np.uint8)
    grid = np.zeros((9, 9, 2), np.float32)
    grid[:, :, 0] = np.linspace(100, 300, 9)[None, :]
    grid[:, :, 1] = np.linspace(100, 300, 9)[:, None]
    probabilities = [0.1] * 64
    probabilities[0] = 0.9
    tools._set_occupancy_ai_correction_capture(AiOccupancyCapture(
        frame.copy(),
        grid.copy(),
        tuple(probabilities),
        0.5,
        "test-model",
        0,
        40,
    ))
    try:
        tools.save_occupancy_ai_corrections("a8  c4, A8")

        records = tools.dataset.records()
        assert len(records) == 2
        assert all(not record.reviewed for record in records)
        by_square = {
            record.metadata["algebraic_square"]: record
            for record in records
        }
        assert by_square["a8"].label == "empty"
        assert by_square["a8"].metadata["original_prediction"] == "occupied"
        assert by_square["c4"].label == "occupied"
        assert by_square["c4"].metadata["original_prediction"] == "empty"
        assert all(
            record.metadata["board_illumination_percent"] == 40
            for record in records
        )
        assert "Saved 2 unreviewed" in window.statusBar().currentMessage()

        tools.save_occupancy_ai_corrections("c4 z9")
        assert len(tools.dataset.records()) == 2
        assert "Invalid square name(s): z9" in (
            window.statusBar().currentMessage()
        )
    finally:
        window.close()


def test_multiple_piece_colour_ai_corrections_are_unreviewed(
    application, tmp_path,
):
    window = QMainWindow()
    diagnostics = window.menuBar().addMenu("Diagnostics")
    tools = install_vision_tools(window, diagnostics)
    tools.dataset = VisionDataset.create(tmp_path / "piece")
    frame = np.full((400, 400, 3), 80, np.uint8)
    grid = np.zeros((9, 9, 2), np.float32)
    grid[:, :, 0] = np.linspace(100, 300, 9)[None, :]
    grid[:, :, 1] = np.linspace(100, 300, 9)[:, None]
    probabilities: list[float | None] = [None] * 64
    probabilities[0] = 0.9
    probabilities[1] = 0.1
    tools._set_piece_colour_ai_correction_capture(PieceColourAiCapture(
        frame.copy(),
        grid.copy(),
        tuple(probabilities),
        0.8,
        "test-colour-model",
        0,
        60,
    ))
    try:
        tools.save_piece_colour_ai_corrections("a8", "b8")

        records = tools.dataset.records()
        assert len(records) == 2
        assert all(not record.reviewed for record in records)
        assert all(
            record.metadata["label_strength"] == "unreviewed-correction"
            for record in records
        )
        by_square = {
            record.metadata["algebraic_square"]: record
            for record in records
        }
        assert by_square["a8"].metadata["piece_colour"] == "white"
        assert by_square["b8"].metadata["piece_colour"] == "black"
        assert by_square["a8"].metadata[
            "piece_colour_ai_original_prediction"
        ] == "white"
        assert all(
            record.metadata["board_illumination_percent"] == 60
            for record in records
        )

        tools.save_piece_colour_ai_corrections("a8", "a8")
        assert len(tools.dataset.records()) == 2
        assert "both White and Black" in window.statusBar().currentMessage()

        tools.save_piece_colour_ai_corrections("c4", "")
        assert len(tools.dataset.records()) == 2
        assert "is not AI-occupied" in window.statusBar().currentMessage()
    finally:
        window.close()


def test_hand_collection_can_run_without_a_piece_dataset(
    application, tmp_path, monkeypatch,
):
    window = QMainWindow()
    tools = install_vision_tools(window)
    frame = np.full((300, 300, 3), 80, np.uint8)
    grid = np.zeros((9, 9, 2), np.float32)
    grid[:, :, 0] = np.linspace(50, 250, 9)[None, :]
    grid[:, :, 1] = np.linspace(50, 250, 9)[:, None]
    monkeypatch.setattr(tools, "live_source", lambda: (frame, grid))
    tools.hand_dataset = VisionDataset.create(tmp_path / "hand-only")
    try:
        tools.start(20_000_000, target="hand")

        assert tools.collector is None
        assert tools.hand_collector is not None
        assert tools.hand_collector.active
        assert tools.collecting
    finally:
        tools.pause()
        if tools.hand_collector is not None:
            tools.hand_collector.close(wait=True)
        window.close()


@pytest.mark.parametrize(
    ("detected_parity", "selected_orientation", "expected_turns"),
    [
        (0, "White at top (180° grid mapping)", 2),
        (1, "White at right in camera view (270° grid mapping)", 3),
    ],
)
def test_piece_collection_records_only_accepted_move(
    application,
    monkeypatch,
    detected_parity,
    selected_orientation,
    expected_turns,
):
    window = QMainWindow()
    tools = install_vision_tools(window)
    window._vision_tools = tools
    frame = np.full((300, 300, 3), 80, np.uint8)
    grid = np.zeros((9, 9, 2), np.float32)
    grid[:, :, 0] = np.linspace(50, 250, 9)[None, :]
    grid[:, :, 1] = np.linspace(50, 250, 9)[:, None]
    selector = QComboBox()
    selector.addItem("Board setup / diagnostic", "diagnostic")
    selector.addItem("Offline game", "offline-game")
    selector.setCurrentIndex(1)
    position = {(7, 4): "K", (0, 4): "k", (4, 3): "P"}
    window._game_mode_selector = selector
    window._game_mode = "offline-game"
    window._piece_synchronizer = SimpleNamespace(position=position)
    window._reference_move_tracker = MagicMock()
    window._persist_move_reference = MagicMock()
    window._alignment_monitor = SimpleNamespace(output_mode="black")
    window._board_quarter_turns = 0
    window._set_piece_recording_orientation = MagicMock(
        side_effect=lambda turns: setattr(
            window,
            "_board_quarter_turns",
            turns,
        )
    )
    window._board_illumination_percent = 35
    window._lichess_game_controller = None
    window._legal_game = SimpleNamespace()
    monkeypatch.setattr(tools, "live_source", lambda: (frame, grid))
    captures = []
    occupancy_ai_enabled = [True]
    occupancy_ai_action = MagicMock()
    occupancy_ai_action.isChecked.side_effect = (
        lambda: occupancy_ai_enabled[0]
    )
    occupancy_ai_action.setChecked.side_effect = (
        lambda checked: occupancy_ai_enabled.__setitem__(0, checked)
    )
    tools.occupancy_ai_action = occupancy_ai_action
    tools.occupancy_ai_model = MagicMock()
    monkeypatch.setattr(
        "src.chess_camera.vision_tools.detect_board_orientation",
        lambda gray, camera_grid: detected_parity,
    )
    monkeypatch.setattr(
        "src.chess_camera.vision_tools.QInputDialog.getItem",
        lambda *args: (selected_orientation, True),
    )
    monkeypatch.setattr(
        "src.chess_camera.vision_tools.QTimer.singleShot",
        lambda delay, callback: callback(),
    )
    collector = SimpleNamespace(
        active=True,
        closed=SimpleNamespace(is_set=lambda: False),
        accepted=lambda capture: captures.append(capture),
        close=MagicMock(),
    )
    monkeypatch.setattr(
        tools,
        "start_writer",
        lambda quota: setattr(tools, "collector", collector) or True,
    )
    try:
        tools.start(20_000_000, target="piece")
        occupancy_ai_action.setChecked.assert_called_once_with(False)
        window._set_piece_recording_orientation.assert_called_once_with(
            expected_turns
        )
        assert selector.currentData() == "offline-game"
        assert window._game_mode == "offline-game"
        assert captures == []

        after = dict(position)
        after[(3, 3)] = after.pop((4, 3))
        vision_move_accepted(window, position, after)

        assert len(captures) == 1
        assert captures[0].previous == position
        assert captures[0].position == after
        assert not captures[0].full_position_snapshot
        assert captures[0].board_illumination_percent == 35
        assert captures[0].projector_state == "black"
        assert captures[0].turns == expected_turns
        assert captures[0].light_square_parity == detected_parity

        submitted = dict(after)
        submitted[(2, 3)] = submitted.pop((3, 3))
        vision_submission(window, after, submitted)
        assert tools.pending_submission is not None
        assert len(captures) == 1
        vision_move_rejected(window)
        assert tools.pending_submission is None
        assert len(captures) == 1

        vision_submission(window, after, submitted)
        vision_move_accepted(window, after, submitted, submission=True)
        assert tools.pending_submission is None
        assert len(captures) == 2
        assert captures[1].previous == after
        assert captures[1].position == submitted
    finally:
        tools.pause()
        window.close()


def test_piece_recording_accepts_odd_camera_grid_orientation() -> None:
    from src.chess_camera.camera_app import CameraWindow

    frame = np.zeros((120, 120, 3), dtype=np.uint8)
    grid = np.zeros((9, 9, 2), dtype=np.float32)
    settings = MagicMock()
    settings.status.return_value = QSettings.Status.NoError
    window = SimpleNamespace(
        _latest_frame=frame,
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(camera_grid=grid)
        ),
        _board_quarter_turns=0,
        _board_orientation_needs_detection=True,
        _piece_side_orientation_needs_detection=True,
        _settings=settings,
        _reference_move_tracker=MagicMock(),
        _persist_move_reference=MagicMock(),
        _refresh_pending_lichess_guidance=MagicMock(),
    )

    CameraWindow._set_piece_recording_orientation(window, 3)

    assert window._board_quarter_turns == 3
    assert window._board_orientation_needs_detection is False
    assert window._piece_side_orientation_needs_detection is False
    window._reference_move_tracker.set_reference.assert_called_once_with(
        frame,
        grid,
        3,
    )


def test_candidate_collection_ranks_at_most_eight_unknown_squares(
    application, monkeypatch,
):
    window = QMainWindow()
    tools = install_vision_tools(window)
    window._vision_tools = tools
    frame = np.full((300, 300, 3), 120, np.uint8)
    grid = np.zeros((9, 9, 2), np.float32)
    grid[:, :, 0] = np.linspace(50, 250, 9)[None, :]
    grid[:, :, 1] = np.linspace(50, 250, 9)[:, None]
    captured = []
    collector = SimpleNamespace(
        active=True,
        closed=SimpleNamespace(is_set=lambda: False),
        interesting_squares=lambda capture: captured.append(capture),
        close=MagicMock(),
    )
    occupancy_model = SimpleNamespace(
        threshold=0.5,
        model_digest="occupancy-model",
        predict_batch=lambda inputs: np.linspace(0.1, 0.9, len(inputs)),
    )
    colour_model = SimpleNamespace(
        confidence_threshold=0.75,
        model_digest="colour-model",
        predict_batch=lambda inputs: np.full(len(inputs), 0.5),
    )
    window._alignment_monitor = SimpleNamespace(output_mode="black")
    window._board_edge_hand_gate = SimpleNamespace(
        capture_baseline=MagicMock()
    )
    window._board_quarter_turns = 2
    window._board_illumination_percent = 80
    tools.collector = collector
    tools.collecting = True
    tools.collection_target = "candidates"
    tools.occupancy_ai_model = occupancy_model
    tools.piece_colour_ai_model = colour_model
    tools.recording_light_square_parity = 0
    tools.candidate_generation = 4
    tools.candidate_clear_frame = np.empty_like(frame)
    tools.candidate_previous_descriptors = tuple(
        np.zeros((16, 16), np.float32)
        for _index in range(64)
    )
    monkeypatch.setattr(tools, "live_source", lambda: (frame, grid))
    try:
        tools._capture_interesting_candidates(4)

        assert len(captured) == 1
        assert len(captured[0].squares) == 8
        assert all(
            candidate.priority <= 1.0
            for candidate in captured[0].squares
        )
        assert captured[0].turns == 2
        assert captured[0].light_square_parity == 0
        assert captured[0].board_illumination_percent == 80
        window._board_edge_hand_gate.capture_baseline.assert_called_once_with(
            frame,
            grid,
        )

        tools._capture_interesting_candidates(4)
        assert len(captured) == 1
    finally:
        tools.pause()
        window.close()
