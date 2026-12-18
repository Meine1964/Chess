import hashlib
import json
import random
import sqlite3
import sys
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPoint, QProcess, QSettings, QTimer, Qt
from PySide6.QtGui import QContextMenuEvent, QTextCursor
from PySide6.QtTest import QTest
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
from src.chess_camera import camera_app
from src.chess_camera.chessboard_widget import LICHESS_DARK, LICHESS_LIGHT, rotate_square
from src.chess_camera.legal_game import LegalGame
from src.chess_camera.live_gameplay_telemetry import LiveGameplayTelemetry
from src.chess_camera.obstruction_ai import (
    ObstructionAiModel,
    prepare_obstruction_input,
)
from src.chess_camera.projector import (
    PROJECTED_FOREGROUND,
    PROJECTED_ILLEGAL_MOVE,
    PROJECTED_LEGAL_MOVE,
    ProjectorWindow,
)
from src.chess_camera.reference_move_tracker import ReferenceMoveTracker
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
    ObstructionCollector,
    ObstructionTest,
    OccupationTest,
    WholeBoardVisionTools,
    _training_image,
)
from scripts.directml_training import ObstructionVisionNet, WholeBoardVisionNet
from scripts.gameplay_holdout import reserve_holdout, score_board, score_obstruction
from scripts.train_board_recognition import (
    _partition_captures,
    board_loss,
    prepare_records,
    select_binary_threshold,
)
from scripts.train_obstruction_detector import (
    _partition_captures as partition_obstruction_captures,
    select_safe_threshold,
)


def camera_frame_and_grid():
    frame = np.zeros((640, 640, 3), np.uint8)
    frame[:, :, 0] = np.arange(640, dtype=np.uint16)[:, None] % 256
    frame[:, :, 1] = np.arange(640, dtype=np.uint16)[None, :] % 256
    grid = np.zeros((9, 9, 2), np.float32)
    grid[:, :, 0] = np.linspace(160, 480, 9)[None, :]
    grid[:, :, 1] = np.linspace(160, 480, 9)[:, None]
    return frame, grid


def test_offline_move_timing_report_shows_automatically_logged_move(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    window = QWidget()
    telemetry = LiveGameplayTelemetry(tmp_path / "measurements.sqlite3")
    game = LegalGame()
    telemetry.frame(
        model_digest="model", mode="offline", game=game,
        position=game.position, frame=object(), at=1,
    )
    telemetry.accept("ordinary", at=1.5, uci="e2e4", san="e4")
    window._live_gameplay_telemetry = telemetry

    dialog = whole_board_tools._OfflineMoveTimingDialog(
        SimpleNamespace(window=window),
    )

    assert "Accepted: 1" in dialog._summary.text()
    assert dialog._table.rowCount() == 1
    assert dialog._table.item(0, 2).text() == "e4 (e2-e4)"
    assert dialog._table.item(0, 4).text() == "0.500 s"
    assert dialog._table.item(0, 5).text() == "--"
    assert dialog._table.item(0, 6).text() == "0.500 s"
    dialog.close()
    window.close()
    app.processEvents()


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


def test_obstruction_test_projects_hand_at_the_oriented_clock_midpoint() -> None:
    app = QApplication.instance() or QApplication([])
    frame, grid = camera_frame_and_grid()
    projector = ProjectorWindow()
    projector.resize(640, 640)
    projector.set_projector_grid(grid)
    projector.set_edge_activity_indicator(True)
    projector.show()
    app.processEvents()
    parent = QWidget()
    parent._projector_window = projector
    parent._latest_frame = frame
    parent._calibration_result = SimpleNamespace(mapping=SimpleNamespace(camera_grid=grid))
    parent._board_quarter_turns = 0
    model = MagicMock()
    model.predict.return_value = 0.94
    model.classify.return_value = "obstructed"
    dialog = ObstructionTest(parent, model)
    try:
        dialog.start()
        baseline = projector.grab().toImage()
        assert baseline.pixelColor(140, 320) != PROJECTED_FOREGROUND
        dialog._step()
        model.predict.assert_not_called()
        centres = ((140, 320), (320, 140), (500, 320), (320, 500))
        for turns, centre in enumerate(centres):
            parent._board_quarter_turns = turns
            parent._latest_frame = frame.copy()
            dialog._step()
            painted = projector.grab().toImage()
            assert [
                point for point in centres if painted.pixelColor(*point) == PROJECTED_FOREGROUND
            ] == [centre]
            assert "obstructed (94%)" in dialog._status.text()
            dialog._step()
            assert projector.grab().toImage() == baseline
            dialog._step()
        for decision in ("clear", "unknown"):
            model.classify.return_value = decision
            parent._latest_frame = frame.copy()
            dialog._step()
            assert projector.grab().toImage() == baseline
            dialog._step()
            dialog._step()
        model.classify.return_value = "obstructed"
        parent._latest_frame = frame.copy()
        dialog._step()
        assert projector.grab().toImage().pixelColor(*centres[-1]) == PROJECTED_FOREGROUND
        dialog.clear()
        assert projector.grab().toImage().pixelColor(*centres[-1]) != PROJECTED_FOREGROUND
        assert not dialog._timer.isActive()
    finally:
        dialog.clear()
        projector.close()


def test_experiment_launcher_requires_idle_board_setup(tmp_path, monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    window = QWidget()
    window._game_mode = "offline-game"
    window._lichess_thread = None
    window._lichess_worker = None
    window._lichess_submission_thread = None
    window._lichess_ai_creation_thread = None
    window._lichess_game_action_thread = None
    window._calibrator = SimpleNamespace(active=False)
    window._exclusive_board_diagnostic_active = False
    window._reset_to_start_requested = False
    window._pending_promotion_selection = None
    tools = WholeBoardVisionTools.__new__(WholeBoardVisionTools)
    tools.window = window
    notice = MagicMock()
    monkeypatch.setattr(whole_board_tools.QMessageBox, "information", notice)
    choose_folder = MagicMock(return_value=str(tmp_path))
    monkeypatch.setattr(whole_board_tools.QFileDialog, "getExistingDirectory", choose_folder)
    launch = MagicMock()
    monkeypatch.setattr(whole_board_tools._BoardAugmentationExperiment, "run", launch)

    tools.run_board_augmentation_experiment()
    notice.assert_called_once()
    choose_folder.assert_not_called()
    window._game_mode = "diagnostic"
    window._lichess_worker = object()
    tools.run_board_augmentation_experiment()
    assert notice.call_count == 2
    launch.assert_not_called()

    window._lichess_worker = None

    def verify_pause() -> None:
        assert window._exclusive_board_diagnostic_active

    launch.side_effect = verify_pause
    tools.run_board_augmentation_experiment()
    launch.assert_called_once_with()
    assert not window._exclusive_board_diagnostic_active
    window.close()
    app.processEvents()


def test_board_evaluation_automatically_leaves_play_but_respects_busy_guard(monkeypatch) -> None:
    game = object()
    window = SimpleNamespace(
        _game_mode="offline-game", _legal_game=game,
        _lichess_thread=object(), _lichess_worker=object(), _lichess_submission_thread=object(),
        _lichess_ai_creation_thread=None, _lichess_game_action_thread=None,
        _lichess_disconnect_requested=False, _toggle_lichess_connection=MagicMock(),
        _calibrator=SimpleNamespace(active=False), _exclusive_board_diagnostic_active=False,
        _reset_to_start_requested=False, _pending_promotion_selection=None,
        _reconciliation_requested=False, _reconciliation_blackout_pending=False,
        _clear_pending_lichess_local_move=MagicMock(), _clear_lichess_game_information=MagicMock(),
        _refresh_lichess_layout=MagicMock(), _cancel_lichess_guidance_activity=MagicMock(),
        _cancel_local_move_projection=MagicMock(), _projector_window=MagicMock(),
        _alignment_monitor=MagicMock(), _board_widget=MagicMock(), _occupancy_status=MagicMock(),
        _reset_occupancy=MagicMock(),
    )
    window._run_exclusive_board_diagnostic = lambda title, run: (
        camera_app.CameraWindow._run_exclusive_board_diagnostic(window, title, run)
    )
    window._activate_board_setup_mode = lambda: setattr(window, "_game_mode", "diagnostic")
    tools = WholeBoardVisionTools.__new__(WholeBoardVisionTools)
    tools.window = window
    notice = MagicMock()
    monkeypatch.setattr(whole_board_tools.QMessageBox, "information", notice)

    assert not tools.board_experiment_ready("Evaluation", automatic_setup=True)
    notice.assert_called_once()
    assert window._game_mode == "offline-game"
    window._toggle_lichess_connection.assert_not_called()

    window._lichess_submission_thread = None
    assert tools.board_experiment_ready("Evaluation", automatic_setup=True)
    job = MagicMock()
    job.windowTitle.return_value = "Evaluation"

    def verify_paused():
        assert window._game_mode == "diagnostic"
        assert window._exclusive_board_diagnostic_active
        window._toggle_lichess_connection.assert_called_once_with()

    job.run.side_effect = verify_paused
    tools._run_board_experiment(job, automatic_setup=True)
    job.run.assert_called_once_with()
    job.deleteLater.assert_called_once_with()
    assert window._legal_game is game
    assert window._game_mode == "diagnostic"
    assert not window._exclusive_board_diagnostic_active
    notice.assert_called_once()


@pytest.mark.parametrize("cancelled", [False, True])
def test_experiment_progress_reports_completion_or_cancels_child(
    tmp_path, monkeypatch, cancelled: bool,
) -> None:
    app = QApplication.instance() or QApplication([])
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    script = scripts / "experiment_board_augmentation.py"
    script.write_text(
        "import time\ntime.sleep(30)\n" if cancelled else
        "import sys\nfrom pathlib import Path\n"
        "folder = Path(sys.argv[sys.argv.index('--workspace') + 1])\n"
        "folder.mkdir()\n(folder / 'report.json').write_text('{}')\n"
        "print('pilot progress', flush=True)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(whole_board_tools, "_PROJECT_ROOT", tmp_path)
    parent = QWidget()
    workspace = tmp_path / "output"
    dialog = whole_board_tools._BoardAugmentationExperiment(parent, workspace)
    if cancelled:
        dialog._process.started.connect(dialog.reject)
    dialog._process.finished.connect(lambda *_: QTimer.singleShot(0, dialog.reject))
    timer = QTimer(dialog)
    timer.setSingleShot(True)
    timer.timeout.connect(dialog.accept)
    timer.start(5000)
    dialog.run()
    timer.stop()
    assert dialog._process.state() == QProcess.ProcessState.NotRunning
    if cancelled:
        assert "Experiment cancelled" in dialog._status.text()
        assert not workspace.exists()
    else:
        assert "pilot progress" in dialog._log.toPlainText()
        assert str(workspace / "report.json") in dialog._status.text()
    parent.close()
    app.processEvents()


def test_obstruction_training_keeps_frozen_sessions_out_of_training(tmp_path) -> None:
    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1)
    dataset.register_piece_set(1, STANDARD_EQUIPMENT_INVENTORY)
    image = np.zeros((CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3), np.uint8)

    def save(session, label):
        return dataset.save_obstruction_capture(
            image, label, verification_status="verified", capture_type="diagnostic",
            frame_timestamp="2026-12-10T12:00:00+00:00",
            session_id=session, board_id=1, piece_set_id=1,
        )

    save("b", "clear")
    save("c", "obstructed")
    save("c", "clear")
    with pytest.raises(ValueError, match="Validation requires verified clear and obstructed"):
        partition_obstruction_captures(dataset)
    assert not dataset.partition_ids("obstruction", "validation")
    save("b", "obstructed")
    _, first_validation = partition_obstruction_captures(dataset)
    added_training = save("a", "clear")
    added_same_session = save("b", "obstructed")
    test_capture = save("d", "clear")
    added_same_test_session = save("d", "obstructed")
    dataset.freeze_partition("obstruction", "test", [test_capture])
    training, validation = partition_obstruction_captures(dataset)
    assert validation == first_validation
    assert added_training in {capture.capture_id for capture in training}
    assert not {added_same_session, test_capture, added_same_test_session} & {
        capture.capture_id for capture in training + validation
    }


def test_holdout_reserves_only_independent_sessions_and_scores_false_clears(tmp_path) -> None:
    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1)
    dataset.register_piece_set(1, STANDARD_EQUIPMENT_INVENTORY)
    image = np.zeros((CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3), np.uint8)
    for session in ("a", "b", "c"):
        for label in ("clear", "obstructed"):
            dataset.save_obstruction_capture(
                image, label, verification_status="verified", capture_type="diagnostic",
                frame_timestamp="2026-12-10T12:00:00+00:00",
                session_id=session, board_id=1, piece_set_id=1,
            )
    training, validation = partition_obstruction_captures(dataset)
    assert reserve_holdout(dataset, "obstruction", training)
    ids = dataset.partition_ids("obstruction", "test")
    heldout = sorted(
        (capture for capture in training if capture.capture_id in ids),
        key=lambda capture: str(capture.obstruction_label),
    )
    assert {capture.session_id for capture in heldout} == {"c"}
    remaining, still_validation = partition_obstruction_captures(dataset)
    assert {capture.session_id for capture in remaining} == {"b"}
    assert still_validation == validation
    model = MagicMock()
    model.classify.side_effect = ["clear", "clear"]
    passed, message = score_obstruction(model, dataset, heldout)
    assert not passed
    assert "false clears 1" in message
    model.classify.side_effect = ["clear", "obstructed"]
    assert score_obstruction(model, dataset, heldout)[0]


def test_board_holdout_requires_confident_occupancy_and_colour(tmp_path) -> None:
    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1)
    dataset.register_piece_set(1, STANDARD_EQUIPMENT_INVENTORY)
    dataset.save_board_capture(
        np.zeros((CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3), np.uint8),
        {(0, 0): "K"}, requested_position=None,
        verification_status="verified", training_mask=[True] * 64,
        capture_type="generated", frame_timestamp="2026-12-10T12:00:00+00:00",
        session_id="holdout", board_id=1, piece_set_id=1,
    )
    captures = dataset.captures("board")
    occupancy = np.zeros((8, 8), np.float32)
    white = occupancy.copy()
    occupancy[0, 0] = 1.0
    white[0, 0] = 1.0
    model = MagicMock(
        occupancy_threshold=0.5, occupancy_uncertainty=0.05, colour_confidence_threshold=0.9,
    )
    model.predict.return_value = BoardProbabilities(occupancy, white)
    assert score_board(model, dataset, captures)[0]
    occupancy[0, 1] = 0.49
    passed, message = score_board(model, dataset, captures)
    assert not passed
    assert "exact boards 0/1" in message
    occupancy[0, 1] = 0.0
    white[0, 0] = 0.85
    passed, message = score_board(model, dataset, captures)
    assert not passed
    assert "colour coverage 0.0%" in message


def test_obstruction_shadow_records_disagreements_without_changing_gate(tmp_path, monkeypatch) -> None:
    frame, grid = camera_frame_and_grid()
    model = MagicMock(model_digest="candidate", threshold=0.4, uncertainty=0.05)
    model.predict.side_effect = [0.1, 0.9]
    model.classify.side_effect = ["clear", "obstructed"]
    directory = tmp_path / "clip"
    clip = whole_board_tools.ObstructionComparison(directory, model, 100.0)
    gate = MagicMock()
    gate.observe.side_effect = [(True, ()), (False, ())]
    tools = whole_board_tools.WholeBoardVisionTools.__new__(whole_board_tools.WholeBoardVisionTools)
    tools.window = SimpleNamespace(
        _latest_frame=frame,
        _calibration_result=SimpleNamespace(mapping=SimpleNamespace(camera_grid=grid)),
        _game_mode="offline-game",
        _board_orientation_needs_detection=False,
        _piece_side_orientation_needs_detection=False,
        _board_quarter_turns=0,
    )
    tools.gameplay_obstruction = gate
    tools.collect_gameplay_obstruction = False
    tools._obstruction_comparison = clip
    monkeypatch.setattr(whole_board_tools, "monotonic", lambda: 101.0)

    try:
        assert tools.observe_gameplay_obstruction()
        tools.window._latest_frame = frame.copy()
        assert not tools.observe_gameplay_obstruction()
        for pending in clip._pending:
            pending.result(timeout=5)
        assert not clip.finish_if_ready(109.0)
        assert not (directory / "comparison.json").exists()
        assert clip.finish_if_ready(110.0)
    finally:
        clip.close(wait=True)

    manifest = json.loads((directory / "comparison.json").read_text(encoding="utf-8"))
    assert manifest["model_digest"] == "candidate"
    assert [(row["edge_blocking"], row["ai_decision"]) for row in manifest["frames"]] == [
        (True, "clear"), (False, "obstructed"),
    ]
    image = cv2.imread(str(directory / manifest["frames"][0]["image"]))
    np.testing.assert_array_equal(image, canonical_board_image(frame, grid, 0))


def test_obstruction_shadow_failure_does_not_publish_a_clip(tmp_path) -> None:
    directory = tmp_path / "clip"
    clip = whole_board_tools.ObstructionComparison(directory, MagicMock(), 100.0)
    try:
        with pytest.raises(ValueError, match="No eligible camera frames"):
            clip.finish_if_ready(110.0)
    finally:
        clip.close(wait=True)
    assert not (directory / "comparison.json").exists()


def test_obstruction_score_separates_premature_clears_and_censored_withdrawals(tmp_path) -> None:
    from src.chess_camera.obstruction_comparison import (
        ComparisonClip,
        ComparisonFrame,
        score_comparison,
    )

    frames = (
        ComparisonFrame(1, "0001.png", 0, False, "obstructed", 10),
        ComparisonFrame(2, "0002.png", 100, True, "clear", 12),
        ComparisonFrame(3, "0003.png", 200, True, "clear", 14),
        ComparisonFrame(4, "0004.png", 300, True, "clear", 16),
        ComparisonFrame(5, "0005.png", 400, True, "clear", 18),
        ComparisonFrame(6, "0006.png", 500, True, "obstructed", 20),
        ComparisonFrame(7, "0007.png", 600, True, "clear", 22),
        ComparisonFrame(9, "0009.png", 700, False, "clear", 24),
        ComparisonFrame(10, "0010.png", 800, False, "clear", 26),
        ComparisonFrame(11, "0011.png", 1100, False, "clear", 28),
        ComparisonFrame(12, "0012.png", 1200, False, "clear", 30),
    )
    clip = ComparisonClip(tmp_path, "digest", "model", frames)
    score = score_comparison(clip, [
        "obstructed", "clear", "clear", "clear", "clear", "obstructed",
        "clear", "clear", "uncertain", "obstructed", None,
    ])

    assert (score.clear_frames, score.obstructed_frames, score.uncertain_frames, score.unreviewed_frames) == (
        6, 3, 1, 1,
    )
    assert score.assessed_clear_ms == 300
    assert score.edge.premature_clear_frames == 2
    assert score.edge.false_block_ms == 300
    assert score.edge.reopen_delays_ms == ()
    assert score.edge.withdrawals_without_reopen == 2
    assert score.ai.premature_clear_frames == 0
    assert score.ai.false_block_ms == 300
    assert score.ai.reopen_delays_ms == (300,)
    assert score.ai.withdrawals_without_reopen == 1
    assert score.ai_processing_p95_ms == 30


def test_obstruction_review_dialog_labels_range_and_reopens_saved_review(tmp_path) -> None:
    from src.chess_camera.obstruction_comparison import ComparisonClip

    app = QApplication.instance() or QApplication([])
    manifest = tmp_path / "comparison.json"
    rows = []
    for index in range(1, 4):
        image = f"{index:04d}.png"
        assert cv2.imwrite(str(tmp_path / image), np.full((24, 24, 3), 100, np.uint8))
        rows.append({
            "image": image, "offset_ms": index * 100, "edge_blocking": True,
            "ai_decision": "clear", "processing_ms": 10,
        })
    document = {"schema_version": 1, "model_digest": "test", "frames": rows}
    manifest.write_text(json.dumps(document), encoding="utf-8")
    clip = ComparisonClip.load(manifest)
    parent = QWidget()
    dialog = whole_board_tools._ObstructionReviewDialog(clip, parent)
    buttons = {button.text(): button for button in dialog.findChildren(QPushButton)}
    buttons["Mark range start"].click()
    buttons["Next"].click()
    buttons["Obstructed"].click()
    buttons["Save review"].click()
    dialog.close()
    app.processEvents()

    assert ComparisonClip.load(manifest).load_review() == ["obstructed", "obstructed", None]
    assert json.loads(manifest.read_text(encoding="utf-8")) == document
    manifest.write_text(json.dumps({**document, "model_digest": "different"}), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        ComparisonClip.load(manifest).load_review()


@pytest.mark.parametrize(
    ("collect_images", "candidate_available"), [(True, True), (True, False), (False, False)],
)
def test_offline_motion_gates_short_reach_independently_of_capture(
    tmp_path, monkeypatch, collect_images: bool, candidate_available: bool,
) -> None:
    _, grid = camera_frame_and_grid()
    quiet = np.full((640, 640, 3), 110, np.uint8)
    entry, handling = quiet.copy(), quiet.copy()
    entry[115:205, 230:340] = 20
    handling[115:310, 230:340] = 20
    gate = whole_board_tools._GameplayObstruction()
    model = MagicMock()
    model.classify.return_value = "obstructed"
    load_model = MagicMock(return_value=model)
    if not candidate_available:
        load_model.side_effect = ValueError("No test candidate.")
    monkeypatch.setattr(whole_board_tools, "_load_obstruction_review_model", load_model)

    def observe(frame):
        return gate.observe(frame, grid, collect_images=collect_images)

    first = quiet.copy()
    assert observe(first)[0]
    for _ in range(10):
        assert observe(first)[0]
    for _ in range(9):
        blocking, _ = observe(quiet.copy())
    assert not blocking
    assert observe(entry)[0]
    assert observe(handling)[0]
    for _ in range(2):
        assert observe(quiet.copy())[0]
    blocking, samples = observe(quiet.copy())
    assert not blocking
    load_model.assert_not_called()
    if not collect_images:
        assert not samples
        return
    assert [phase for phase, _ in samples] == ["entry", "handling", "quiet"]
    assert samples[1][1].image is handling

    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1)
    dataset.register_piece_set(1, STANDARD_EQUIPMENT_INVENTORY)
    advisory_error = whole_board_tools._save_reach_frames(
        dataset, samples, grid, 0, "offline-game", 1, 1, 20, tmp_path / "library",
    )
    assert advisory_error == (
        None if candidate_available else "Gameplay obstruction advisory unavailable: No test candidate."
    )
    load_model.assert_called_once_with(tmp_path / "library")
    captures = dataset.captures("obstruction")
    assert {capture.metadata["reach_phase"] for capture in captures} == {"entry", "handling", "quiet"}
    assert len({capture.metadata["reach_id"] for capture in captures}) == 1
    assert {capture.metadata["advisory_decision"] for capture in captures} == {
        "obstructed" if candidate_available else "unavailable",
    }
    assert {(c.obstruction_label, c.verification_status, c.session_id) for c in captures} == {
        ("unknown", "unverified", "offline-game"),
    }


def test_ai_obstruction_episode_saves_entry_peak_and_clear_transition(
    tmp_path,
) -> None:
    frame, grid = camera_frame_and_grid()
    entry, peak, clear = frame.copy(), frame.copy(), frame.copy()
    entry[10:20, 10:20] = 30
    peak[10:30, 10:30] = 60
    collector = whole_board_tools._GameplayAiObstructionCapture()

    assert not collector.observe(
        entry,
        whole_board_tools.ObstructionResult("obstructed", 0.8),
        blocking=True,
        collect_images=True,
    )
    assert not collector.observe(
        peak,
        whole_board_tools.ObstructionResult("obstructed", 0.95),
        blocking=True,
        collect_images=True,
    )
    assert not collector.observe(
        clear,
        whole_board_tools.ObstructionResult("clear", 0.1),
        blocking=True,
        collect_images=True,
    )
    samples = collector.observe(
        clear,
        whole_board_tools.ObstructionResult("clear", 0.1),
        blocking=False,
        collect_images=True,
    )

    assert [phase for phase, _sample in samples] == [
        "entry",
        "peak",
        "clear",
    ]
    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1)
    dataset.register_piece_set(1, STANDARD_EQUIPMENT_INVENTORY)
    assert whole_board_tools._save_ai_obstruction_frames(
        dataset,
        samples,
        grid,
        0,
        "offline-game",
        1,
        1,
        20,
        "model-digest",
    ) is None

    captures = dataset.captures("obstruction")
    assert {capture.metadata["episode_phase"] for capture in captures} == {
        "entry",
        "peak",
        "clear",
    }
    assert len({capture.metadata["episode_id"] for capture in captures}) == 1
    assert {capture.metadata["label_provenance"] for capture in captures} == {
        "gameplay-obstruction-ai",
    }
    assert {capture.metadata["model_digest"] for capture in captures} == {
        "model-digest",
    }
    assert {(c.obstruction_label, c.verification_status) for c in captures} == {
        ("unknown", "unverified"),
    }


def test_disabling_ai_obstruction_collection_discards_pending_episode() -> None:
    frame, _grid = camera_frame_and_grid()
    collector = whole_board_tools._GameplayAiObstructionCapture()
    assert not collector.observe(
        frame,
        whole_board_tools.ObstructionResult("obstructed", 0.9),
        blocking=True,
        collect_images=True,
    )
    assert not collector.observe(
        frame,
        whole_board_tools.ObstructionResult("clear", 0.1),
        blocking=True,
        collect_images=False,
    )
    assert not collector.observe(
        frame,
        whole_board_tools.ObstructionResult("clear", 0.1),
        blocking=False,
        collect_images=True,
    )


@pytest.mark.parametrize("mode", ["offline-game", "lichess", "diagnostic"])
def test_capture_occupation_error_saves_current_position_without_gameplay_checks(
    tmp_path, monkeypatch, mode: str,
) -> None:
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    warning = MagicMock()
    monkeypatch.setattr(QMessageBox, "warning", warning)
    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1)
    dataset.register_piece_set(2, STANDARD_EQUIPMENT_INVENTORY)
    frame, grid = camera_frame_and_grid()
    game = LegalGame()
    game.apply_move((6, 4), (4, 4))
    fen = game.fen
    displayed = (set(game.position) - {(4, 4)}) | {(3, 5)}
    status = MagicMock()
    window = SimpleNamespace(
        _lichess_game_controller=(
            SimpleNamespace(physical_position=game.position, physical_fen=fen, server_fen=LegalGame().fen)
            if mode == "lichess" else None
        ),
        _exclusive_board_diagnostic_active=mode == "diagnostic",
        _game_mode="offline-game" if mode == "offline-game" else "diagnostic",
        _offline_camera_paused=mode == "offline-game",
        _reference_move_tracker=SimpleNamespace(initialized=False),
        _camera_geometry_ready=False,
        _latest_frame=frame,
        _calibration_result=SimpleNamespace(mapping=SimpleNamespace(camera_grid=grid)),
        _calibrator=SimpleNamespace(active=False),
        _board_orientation_needs_detection=False,
        _piece_side_orientation_needs_detection=False,
        _board_quarter_turns=1,
        _legal_game=game if mode == "offline-game" else LegalGame(),
        _board_widget=SimpleNamespace(occupied_squares=displayed, pieces=game.position),
        _projector_window=SimpleNamespace(output_mode="black"),
        _board_illumination_percent=20,
        statusBar=lambda: status,
    )
    tools = WholeBoardVisionTools.__new__(WholeBoardVisionTools)
    tools.window = window
    tools.board_dataset = dataset
    tools.session_id = "game-session"
    tools.board_id = 1
    tools.piece_set_id = 2
    tools.capture_occupation_error()
    warning.assert_not_called()
    status.showMessage.assert_called_once()
    [capture] = dataset.captures("board")
    assert capture.fen_piece_placement == fen.split()[0]
    expected_game_fen = None if mode == "diagnostic" else fen
    assert capture.metadata["accepted_game_fen"] == expected_game_fen
    assert capture.session_id == "game-session"
    assert capture.verification_status == "unverified"
    assert not prepare_records(dataset, [capture])
    expected_image = canonical_board_image(frame, grid, 1)
    saved_image = dataset.image(capture)
    assert saved_image.shape == expected_image.shape
    assert np.mean(np.abs(saved_image.astype(np.int16) - expected_image)) < 2

    explorer = ImageExplorer(dataset, parent, capture_id=capture.capture_id)
    assert explorer._board.reconciliation_squares == {(4, 4), (3, 5)}
    explorer._set_square_piece((4, 4), None)
    explorer._set_square_piece((3, 5), "P")
    [edited] = dataset.captures("board")
    assert edited.verification_status == "unverified"
    explorer._accept_image.click()
    [accepted] = dataset.captures("board")
    assert accepted.verification_status == "verified"
    assert accepted.fen_piece_placement != capture.fen_piece_placement
    assert accepted.metadata["accepted_game_fen"] == expected_game_fen
    assert game.fen == fen
    assert len(prepare_records(dataset, [accepted])) == 1
    explorer.close()
    parent.close()
    app.processEvents()

    window._latest_frame = None
    tools.capture_occupation_error()
    warning.assert_called_once_with(
        window, "Capture occupation error", "Could not save the capture without a live camera frame.",
    )
    assert dataset.captures("board") == [accepted]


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


def test_isolated_augmentation_pilot_runs_both_models_without_changing_source(tmp_path, monkeypatch) -> None:
    import torch

    from scripts import experiment_board_augmentation as experiment

    monkeypatch.setattr(experiment, "_directml_gpu", lambda: (torch.device("cpu"), "CPU smoke test"))

    dataset = WholeBoardDataset.create(tmp_path / "source")
    dataset.register_board(1)
    dataset.register_piece_set(1, STANDARD_EQUIPMENT_INVENTORY)

    def capture(index: int, session: str, capture_type: str) -> str:
        image = np.full((CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3), index + 30, np.uint8)
        return dataset.save_board_capture(
            image, {(0, index): "k", (7, 4): "K"}, requested_position=None,
            verification_status="verified", training_mask=[True] * 64,
            capture_type=capture_type, frame_timestamp="2026-12-10T12:00:00+00:00",
            session_id=session, board_id=1, piece_set_id=1,
        )

    training = capture(0, "fit", "generated")
    test = capture(1, "test", "generated")
    sibling = capture(2, "test", "generated")
    validation = [capture(3, "game1", "gameplay"), capture(4, "game2", "gameplay")]
    capture(5, "game2", "diagnostic")
    dataset.freeze_partition("board", "test", [test])
    before = dataset.path.read_bytes()
    output = tmp_path / "pilot"

    real_loss = experiment.board_loss
    calls = 0

    def fail_in_second_jitter_epoch(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise UnicodeDecodeError("utf-8", b"\xe5", 0, 1, "invalid continuation byte")
        return real_loss(*args, **kwargs)

    monkeypatch.setattr(experiment, "board_loss", fail_in_second_jitter_epoch)
    with pytest.raises(UnicodeDecodeError):
        experiment.run(dataset.root, output, epochs=2, batch_size=1)
    failure = json.loads((output / "B-jitter.failure.json").read_text(encoding="utf-8"))
    assert failure["completed_epochs"] == 1
    assert (failure["epoch"], failure["batch"], failure["operation"]) == (2, 1, "board loss")
    assert failure["capture_ids"] == [training]
    assert "UnicodeDecodeError" in failure["traceback"]
    assert not (output / "report.json").exists()

    monkeypatch.setattr(experiment, "board_loss", real_loss)
    with pytest.raises(ValueError, match="original run arguments"):
        experiment.run(dataset.root, output, epochs=3, batch_size=1, resume=True)
    experiment.run(dataset.root, output, epochs=2, batch_size=1, resume=True)
    uninterrupted = tmp_path / "uninterrupted"
    experiment.run(dataset.root, uninterrupted, epochs=2, batch_size=1)

    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["manifest"]["training"]["captures"] == [training]
    assert report["manifest"]["validation"]["captures"] == validation
    assert sibling not in report["manifest"]["training"]["captures"]
    for name in ("A-control", "B-jitter"):
        result = report["results"][name]
        assert result["clean"]["overall"]["full_boards"] == 2
        assert result["stress"]["overall"]["full_boards"] == 8
        assert result["clean"]["overall"]["colour_eligible"] == 4
        checkpoint = torch.load(output / f"{name}.latest.pt", weights_only=True)
        assert checkpoint["completed_epochs"] == checkpoint["steps"] == 2
        recovered = torch.load(output / f"{name}.pt", weights_only=True)
        expected = torch.load(uninterrupted / f"{name}.pt", weights_only=True)
        assert all(torch.equal(tensor, expected[key]) for key, tensor in recovered.items())
    assert dataset.path.read_bytes() == before


def test_experiment_stops_before_creating_workspace_without_gpu(tmp_path, monkeypatch) -> None:
    from scripts.experiment_board_augmentation import run

    monkeypatch.setitem(sys.modules, "torch_directml", SimpleNamespace(is_available=lambda: False))
    output = tmp_path / "pilot"
    with pytest.raises(RuntimeError, match="CPU fallback is disabled"):
        run(tmp_path / "dataset", output)
    assert not output.exists()


def test_experiment_jitter_moves_the_view_by_a_fraction_of_one_square() -> None:
    from scripts.experiment_board_augmentation import jitter

    image = np.full((240, 240, 3), 50, np.uint8)
    image[120, 120] = 255
    shifted = jitter(image, (0.05, -0.05, 0))
    assert np.all(shifted[119, 121] == 255)
    assert np.all(shifted[40:200, 40:200] >= 50)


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

    start = buttons["Standard starting position"]
    start.click()
    assert dataset.captures("board") == [record]
    [projected] = projector.show_training_position.call_args.args
    assert len(projected) == 32
    assert {(0, 4, "BK"), (7, 4, "WK"), (1, 0, "BP"), (6, 0, "WP")} <= set(projected)
    buttons["Capture and review"].click()
    assert not start.isEnabled()
    window._latest_frame = frame.copy()
    collector._capture_timer.stop()
    collector._capture()
    reviewed = next(item for item in dataset.captures() if item.capture_id != record.capture_id)
    assert reviewed.verification_status == "verified"
    assert reviewed.metadata["illumination_level"] == 35
    assert reviewed.requested_fen_piece_placement == reviewed.fen_piece_placement
    assert reviewed.fen_piece_placement == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
    assert random_illumination.call_args_list == [((10, 60), {})] * 3
    assert all(reviewed.training_mask)
    tools.show_explorer.assert_called_once_with(capture_id=reviewed.capture_id)
    assert start.isEnabled()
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
    monkeypatch.setattr(whole_board_tools, "_load_board_review_model", lambda settings: model)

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


def test_explorer_board_clicks_execute_legal_moves_for_either_colour(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1)
    dataset.register_piece_set(1, STANDARD_EQUIPMENT_INVENTORY)
    capture_id = dataset.save_board_capture(
        np.zeros((CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3), np.uint8),
        LegalGame().position, requested_position=None,
        verification_status="unverified", training_mask=[True] * 64,
        capture_type="generated", frame_timestamp="2026-12-10T12:00:00+00:00",
        session_id="run", board_id=1, piece_set_id=1,
    )
    explorer = ImageExplorer(dataset, parent, capture_id=capture_id)

    explorer._board_square_clicked(6, 4)
    assert explorer._board.selected_square == (6, 4)
    explorer._board_square_clicked(4, 4)
    explorer._board_square_clicked(1, 4)
    explorer._board_square_clicked(3, 4)

    [saved] = dataset.captures()
    position = parse_fen_piece_placement(saved.fen_piece_placement or "")
    assert (6, 4) not in position
    assert position[(4, 4)] == "P"
    assert (1, 4) not in position
    assert position[(3, 4)] == "p"
    assert {(6, 4), (4, 4), (1, 4), (3, 4)} <= {
        divmod(index, 8) for index in saved.verified_squares
    }
    assert explorer._board.selected_square is None
    assert explorer._move_status.text() == "Moved e7-e5."

    explorer.close()
    parent.close()
    app.processEvents()


def test_explorer_illegal_board_destination_preserves_position_and_selection(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1)
    dataset.register_piece_set(1, STANDARD_EQUIPMENT_INVENTORY)
    capture_id = dataset.save_board_capture(
        np.zeros((CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3), np.uint8),
        LegalGame().position, requested_position=None,
        verification_status="verified", training_mask=[True] * 64,
        capture_type="generated", frame_timestamp="2026-12-10T12:00:00+00:00",
        session_id="run", board_id=1, piece_set_id=1,
    )
    original = dataset.captures()[0].fen_piece_placement
    explorer = ImageExplorer(dataset, parent, capture_id=capture_id)

    explorer._board_square_clicked(6, 4)
    explorer._board_square_clicked(3, 4)

    assert dataset.captures()[0].fen_piece_placement == original
    assert explorer._board.selected_square == (6, 4)
    assert explorer._move_status.text() == (
        "e2-e5 is not legal. Choose another destination."
    )

    explorer.close()
    parent.close()
    app.processEvents()


def test_explorer_board_clicks_assume_castling_rights(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1)
    dataset.register_piece_set(1, STANDARD_EQUIPMENT_INVENTORY)
    capture_id = dataset.save_board_capture(
        np.zeros((CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3), np.uint8),
        parse_fen_piece_placement("k7/8/8/8/8/8/8/4K2R"),
        requested_position=None, verification_status="unverified",
        training_mask=[True] * 64, capture_type="generated",
        frame_timestamp="2026-12-10T12:00:00+00:00", session_id="run",
        board_id=1, piece_set_id=1,
    )
    explorer = ImageExplorer(dataset, parent, capture_id=capture_id)

    explorer._board_square_clicked(7, 4)
    explorer._board_square_clicked(7, 6)

    [saved] = dataset.captures()
    position = parse_fen_piece_placement(saved.fen_piece_placement or "")
    assert position == {(0, 0): "k", (7, 5): "R", (7, 6): "K"}
    assert {(7, 4), (7, 5), (7, 6), (7, 7)} <= {
        divmod(index, 8) for index in saved.verified_squares
    }

    explorer.close()
    parent.close()
    app.processEvents()


def test_explorer_board_clicks_assume_adjacent_pawn_en_passant(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1)
    dataset.register_piece_set(1, STANDARD_EQUIPMENT_INVENTORY)
    capture_id = dataset.save_board_capture(
        np.zeros((CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3), np.uint8),
        parse_fen_piece_placement("k7/8/8/3pP3/8/8/8/7K"),
        requested_position=None, verification_status="unverified",
        training_mask=[True] * 64, capture_type="generated",
        frame_timestamp="2026-12-10T12:00:00+00:00", session_id="run",
        board_id=1, piece_set_id=1,
    )
    explorer = ImageExplorer(dataset, parent, capture_id=capture_id)

    explorer._board_square_clicked(3, 4)
    explorer._board_square_clicked(2, 3)

    [saved] = dataset.captures()
    position = parse_fen_piece_placement(saved.fen_piece_placement or "")
    assert position == {(0, 0): "k", (2, 3): "P", (7, 7): "K"}
    assert {(3, 3), (3, 4), (2, 3)} <= {
        divmod(index, 8) for index in saved.verified_squares
    }

    explorer.close()
    parent.close()
    app.processEvents()


@pytest.mark.parametrize("previously_accepted", [False, True])
def test_acceptance_includes_automatically_masked_gameplay_squares(
    tmp_path, previously_accepted: bool,
) -> None:
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1)
    dataset.register_piece_set(1, STANDARD_EQUIPMENT_INVENTORY)
    position = {(0, 0): "K"}
    capture_id = dataset.save_board_capture(
        np.zeros((CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3), np.uint8),
        position, requested_position=None, verification_status="partially_verified",
        training_mask=[True, False] + [True] * 62, capture_type="gameplay",
        frame_timestamp="2026-12-10T12:00:00+00:00", session_id="run",
        board_id=1, piece_set_id=1,
        metadata={"verified_squares": list(range(64))} if previously_accepted else None,
    )
    dataset.freeze_partition("board", "test", [capture_id])
    masked = [False, False] + [True] * 62
    dataset.review_board_capture(capture_id, position, masked, "partially_verified")
    if previously_accepted:
        # Reproduce a legacy acceptance that left the automatic mask unchanged.
        with dataset._connect() as connection, connection:
            connection.execute(
                "UPDATE captures SET metadata=? WHERE id=?",
                (json.dumps({"verified_squares": list(range(64))}), capture_id),
            )
        dataset = WholeBoardDataset(tmp_path)
    else:
        explorer = ImageExplorer(dataset, parent)
        explorer._accept_image.click()
        explorer.close()
        app.processEvents()

    [accepted] = dataset.captures("board")
    assert accepted.verified_squares == set(range(64))
    assert accepted.training_mask == (False,) + (True,) * 63
    [record] = prepare_records(dataset, [accepted])
    assert record[3][0, 0, :2].tolist() == [0.0, 1.0]
    assert capture_id in dataset.partition_ids("board", "test")
    assert WholeBoardDataset(tmp_path).captures("board") == [accepted]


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


@pytest.mark.parametrize("projected", [False, True])
def test_obstruction_collector_saves_labelled_burst_and_undoes_one_image(
    tmp_path, monkeypatch, projected: bool,
) -> None:
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1)
    dataset.register_piece_set(2, STANDARD_EQUIPMENT_INVENTORY)
    frame, grid = checkerboard_frame_and_grid()
    projector = SimpleNamespace(
        isVisible=lambda: projected,
        output_mode="black",
        effective_board_illumination_percent=24,
    )
    projector.set_board_illumination_percent = lambda value: setattr(
        projector, "effective_board_illumination_percent", value,
    )
    monkeypatch.setattr(whole_board_tools, "randint", lambda minimum, maximum: 30)
    tone = MagicMock()
    monkeypatch.setattr(ObstructionCollector, "_play_capture_tone", tone)
    window = SimpleNamespace(
        _latest_frame=frame,
        _calibration_result=SimpleNamespace(mapping=SimpleNamespace(camera_grid=grid)),
        _camera_geometry_ready=True,
        _board_quarter_turns=0,
        _projector_window=projector,
        _board_illumination_percent=24,
    )
    tools = SimpleNamespace(
        window=window, obstruction_dataset=dataset, board_id=1, piece_set_id=2,
    )
    collector = ObstructionCollector(tools, parent)

    def tick() -> None:
        assert collector._timer.isActive()
        collector._timer.stop()
        collector._timer.timeout.emit()

    collector._clear.click()
    window._latest_frame = frame.copy()
    tick()
    [clear] = dataset.captures("obstruction")
    assert clear.obstruction_label == "clear"

    collector._obstructed.click()
    assert collector._timer.interval() == 1000
    for remaining in (2, 1):
        tick()
        assert f"in {remaining}" in collector._status.text()
        assert dataset.captures("obstruction") == [clear]
    for value in (80, 120, 160):
        assert collector._timer.interval() == 1000
        window._latest_frame = np.full_like(frame, value)
        tick()

    captures = dataset.captures("obstruction")
    assert len(captures) == 4
    assert tone.call_count == len(captures)
    assert {capture.session_id for capture in captures} == {clear.session_id}
    assert all(capture.verification_status == "verified" for capture in captures)
    assert all((capture.board_id, capture.piece_set_id) == (1, 2) for capture in captures)
    assert [item.metadata["illumination_level"] for item in captures] == (
        [30, 31, 30, 31] if projected else [0] * 4
    )
    assert projector.effective_board_illumination_percent == 24
    obstructed = [item for item in captures if item.obstruction_label == "obstructed"]
    assert [int(dataset.image(item)[0, 0, 0]) for item in obstructed] == [80, 120, 160]
    assert "1 clear, 3 obstructed" in collector._counts.text()
    collector._undo.click()
    assert "1 clear, 2 obstructed" in collector._counts.text()
    assert dataset.captures("obstruction") == captures[:-1]

    collector._clear.click()
    tick()
    assert "No fresh frame" in collector._status.text()
    assert dataset.captures("obstruction") == captures[:-1]
    assert projector.effective_board_illumination_percent == 24
    if projected:
        collector._clear.click()
        projector.effective_board_illumination_percent = 0
        window._latest_frame = frame.copy()
        tick()
        assert "illumination was interrupted" in collector._status.text()
        assert dataset.captures("obstruction") == captures[:-1]
        assert projector.effective_board_illumination_percent == 24
    collector._obstructed.click()
    tick()
    tick()
    if projected:
        assert projector.effective_board_illumination_percent != 24
    collector.reject()
    assert not collector._timer.isActive()
    assert tone.call_count == len(captures)
    assert projector.effective_board_illumination_percent == 24

    reopened = ObstructionCollector(tools, parent)
    reopened._clear.click()
    window._latest_frame = frame.copy()
    reopened._timer.stop()
    reopened._timer.timeout.emit()
    assert len({item.session_id for item in dataset.captures("obstruction")}) == 2
    reopened.reject()
    app.processEvents()


def test_explorer_autosaves_obstruction_dropdown_selection(tmp_path) -> None:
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
    choice = explorer._obstruction_choice
    assert not choice.isEditable()
    assert [choice.itemText(i) for i in range(choice.count())] == [
        "Obstructed", "Not obstructed",
    ]
    assert choice.currentIndex() == -1
    assert choice.placeholderText() == "Unlabelled"
    assert not choice.styleSheet()
    assert dataset.captures("obstruction")[0].obstruction_label == "unknown"

    for label in ("clear", "obstructed"):
        index = choice.findData(label)
        choice.setCurrentIndex(index)
        choice.activated.emit(index)
        painted = choice.grab().toImage()
        background = painted.pixelColor(painted.width() // 2, painted.height() // 2)
        if label == "clear":
            assert background.green() > max(background.red(), background.blue()) + 25
        else:
            assert background.red() > max(background.green(), background.blue()) + 25
        [capture] = dataset.captures("obstruction")
        assert capture.obstruction_label == label
        assert capture.verification_status == "verified"
    explorer.close()
    reopened = ImageExplorer(dataset, parent, task="obstruction", capture_id=capture_id)
    assert reopened._obstruction_choice.currentText() == "Obstructed"
    reopened.close()


def test_obstruction_explorer_filters_confident_disagreements(tmp_path, monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1)
    dataset.register_piece_set(1, STANDARD_EQUIPMENT_INVENTORY)
    image = np.zeros((CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3), np.uint8)
    clear, obstructed, uncertain, agreement, unlabelled = [
        dataset.save_obstruction_capture(
            image, label, verification_status="unverified" if label == "unknown" else "verified",
            capture_type="diagnostic", frame_timestamp="2026-12-10T12:00:00+00:00",
            session_id="run", board_id=1, piece_set_id=1,
        )
        for label in ("clear", "obstructed", "clear", "clear", "unknown")
    ]
    captures = dataset.captures("obstruction")
    probabilities = {clear: 0.9, obstructed: 0.1, uncertain: 0.5, agreement: 0.1}
    model = MagicMock(threshold=0.5, uncertainty=0.1)
    model.predict.side_effect = [
        probabilities[capture.capture_id] for capture in captures if capture.capture_id != unlabelled
    ]
    model.classify.side_effect = lambda probability: whole_board_tools.ObstructionAiModel.classify(
        model, probability,
    )
    load = MagicMock(side_effect=ValueError("No evaluated Obstruction AI model."))
    monkeypatch.setattr(whole_board_tools, "_load_obstruction_review_model", load)

    explorer = ImageExplorer(dataset, parent, task="obstruction")
    explorer._filter.setCurrentIndex(1)
    assert explorer._filter.currentText() == "All images"
    assert "No evaluated Obstruction AI model." in explorer._scan_status.text()

    load.side_effect = None
    load.return_value = model
    explorer._filter.setCurrentIndex(1)
    assert "Checking 4 images" in explorer._scan_status.text()
    while explorer._scan_queue:
        explorer._scan_image()
    assert {capture.capture_id for capture in explorer._captures} == {clear, obstructed}
    assert dataset.captures("obstruction") == captures

    explorer._go_to_first_unlabelled()
    assert explorer._first_unlabelled is not None
    assert not explorer._first_unlabelled.isEnabled()
    explorer._reload_captures(clear)
    explorer._display()
    assert "Saved: Not obstructed. AI: Obstructed (90% obstruction)." == (
        explorer._disagreement_status.text()
    )
    explorer._select_obstruction_label("obstructed")
    assert [capture.capture_id for capture in explorer._captures] == [obstructed]
    explorer._select_obstruction_label("clear")
    assert not explorer._captures
    assert "No images match the filter." == explorer._details.text()
    explorer._filter.setCurrentIndex(0)
    assert explorer._first_unlabelled.isEnabled()
    explorer.close()
    app.processEvents()


def test_obstruction_explorer_keyboard_review_advances_only_after_save(tmp_path, monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    dataset = WholeBoardDataset.create(tmp_path)
    dataset.register_board(1)
    dataset.register_piece_set(1, STANDARD_EQUIPMENT_INVENTORY)
    image = np.zeros((CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3), np.uint8)
    for _ in range(3):
        dataset.save_obstruction_capture(
            image, "unknown", verification_status="unverified",
            capture_type="diagnostic", frame_timestamp="2026-12-10T12:00:00+00:00",
            session_id="run", board_id=1, piece_set_id=1,
        )
    explorer = ImageExplorer(dataset, parent, task="obstruction")
    explorer.show()
    app.processEvents()
    first = next(
        button for button in explorer.findChildren(QPushButton) if button.text() == "First image"
    )
    first_unlabelled = next(
        button for button in explorer.findChildren(QPushButton)
        if button.text() == "First unlabelled image"
    )
    first.click()
    assert explorer._index == 0
    choice = explorer._obstruction_choice
    choice.setFocus()
    QTest.keyClick(choice, Qt.Key.Key_Right)
    assert explorer._index == 1
    QTest.keyClick(choice, Qt.Key.Key_Left)
    assert explorer._index == 0
    with monkeypatch.context() as patch:
        patch.setattr(
            dataset, "review_obstruction_capture",
            MagicMock(side_effect=sqlite3.OperationalError("database is locked")),
        )
        QTest.keyClick(choice, Qt.Key.Key_N)
        assert explorer._index == 0
        assert "database is locked" in explorer._edit_state.text()
    QTest.keyClick(choice, Qt.Key.Key_N)
    assert explorer._index == 1
    QTest.keyClick(choice, Qt.Key.Key_Right)
    assert explorer._index == 2
    first_unlabelled.click()
    assert explorer._index == 1
    QTest.keyClick(choice, Qt.Key.Key_O)
    assert explorer._index == 2
    QTest.keyClick(choice, Qt.Key.Key_N)
    assert explorer._index == 2
    assert [item.obstruction_label for item in dataset.captures("obstruction")] == [
        "clear", "obstructed", "clear",
    ]
    assert not first_unlabelled.isEnabled()
    first.click()
    assert explorer._index == 0
    captures = dataset.captures("obstruction")
    confirm_delete = MagicMock(return_value=QMessageBox.StandardButton.Cancel)
    monkeypatch.setattr(QMessageBox, "question", confirm_delete)
    explorer._notes.setFocus()
    QTest.keyClick(explorer._notes, Qt.Key.Key_Delete)
    confirm_delete.assert_not_called()
    assert dataset.captures("obstruction") == captures
    choice.setFocus()
    explorer._delete.click()
    confirm_delete.assert_called_once()
    assert dataset.captures("obstruction") == captures
    confirm_delete.reset_mock()
    QTest.keyClick(choice, Qt.Key.Key_Delete)
    confirm_delete.assert_not_called()
    assert dataset.captures("obstruction") == captures[1:]
    explorer.close()


def test_board_model_selection_updates_both_consumers_only_after_load(
    tmp_path, monkeypatch,
) -> None:
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    lichess_connection = object()
    game = object()
    occupied = frozenset({(1, 0)})
    window = SimpleNamespace(
        _settings=settings,
        _board_model_path="",
        _board_model_digest="",
        _game_mode="offline-game",
        _lichess_worker=lichess_connection,
        _lichess_game_controller=game,
        _vision_tools=SimpleNamespace(board_operation_in_progress=lambda: False),
        _pending_lichess_local_move=((1, 0), (2, 0)),
        _reconciliation_requested=False,
        _offline_restore_requested=False,
        _latest_stable_occupied_ui=occupied,
        _gameplay_confirmation_occupied_ui=occupied,
        _occupancy_detector=MagicMock(),
        _reference_move_tracker=MagicMock(),
    )
    predictor = object()
    load = MagicMock(side_effect=[ValueError("incompatible artifact"), predictor])
    monkeypatch.setattr(camera_app, "load_playable_model", load)
    window._install_board_recognition_model = (
        lambda model, path, digest: camera_app.CameraWindow._install_board_recognition_model(window, model, path, digest)
    )

    with pytest.raises(ValueError, match="apply the model selection again"):
        camera_app.CameraWindow._select_board_recognition_model(window, "trial.onnx", "digest")
    load.assert_not_called()
    window._pending_lichess_local_move = None

    with pytest.raises(ValueError, match="incompatible artifact"):
        camera_app.CameraWindow._select_board_recognition_model(window, "trial.onnx", "digest")
    window._occupancy_detector.set_model.assert_not_called()
    window._reference_move_tracker.set_board_recognition_model.assert_not_called()
    assert window._board_model_path == ""
    assert window._gameplay_confirmation_occupied_ui == occupied

    camera_app.CameraWindow._select_board_recognition_model(window, "trial.onnx", "digest")
    window._occupancy_detector.set_model.assert_called_once_with(predictor)
    window._reference_move_tracker.set_board_recognition_model.assert_called_once_with(predictor)
    window._reference_move_tracker.reset_activity.assert_called_once_with()
    assert window._gameplay_confirmation_occupied_ui is None
    assert window._game_mode == "offline-game"
    assert window._lichess_worker is lichess_connection
    assert window._lichess_game_controller is game
    assert settings.value(camera_app._BOARD_MODEL_PATH_SETTING) == "trial.onnx"
    assert settings.value(camera_app._BOARD_MODEL_DIGEST_SETTING) == "digest"


def test_obstruction_evaluation_loads_batch_report_and_runs_only_selected_arm(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    parent._settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    parent._settings.setValue(whole_board_tools._OBSTRUCTION_EVALUATION_WORKSPACE_SETTING, str(tmp_path))
    report = tmp_path / "report.json"
    report.write_text(json.dumps({
        "schema_version": 1, "seed": 17, "epochs": 20, "batch_size": 8, "device": "directml",
        "split": {"train": [], "validation": [], "test": []},
        "results": [{
            "candidate": "current-none", "false_clears": 1, "obstructed_images": 45,
            "false_blocks": 2, "clear_images": 30, "unknown_clear": 1, "unknown_obstructed": 3,
            "median_ms": 3.2, "p95_ms": 4.5, "model_digest": "a" * 64,
        }],
    }), encoding="utf-8")
    (tmp_path / "current-none.onnx").touch()
    (tmp_path / "current-none.json").touch()
    tools = SimpleNamespace(
        window=parent, board_experiment_ready=MagicMock(return_value=True), _run_board_experiment=MagicMock(),
        test_obstruction=MagicMock(),
    )
    dialog = whole_board_tools._ObstructionEvaluationDialog(tools)
    try:
        assert dialog._table.item(1, 2).text() == "1 / 45"
        assert "Not evaluated" in dialog._table.item(2, 0).text()
        tools._run_board_experiment.assert_not_called()
        tested = dialog._table.cellWidget(1, 7)
        untested = dialog._table.cellWidget(2, 7)
        assert isinstance(tested, QPushButton) and tested.isEnabled()
        assert isinstance(untested, QPushButton) and not untested.isEnabled()
        tested.click()
        tools.test_obstruction.assert_called_once_with(tmp_path / "current-none.onnx", expected_digest="a" * 64)
        button = dialog._table.cellWidget(2, 6)
        assert isinstance(button, QPushButton)
        button.click()
        tools.board_experiment_ready.assert_called_once_with("Obstruction AI evaluation", automatic_setup=True)
        call = tools._run_board_experiment.call_args
        job = call.args[0]
        assert call.kwargs == {"automatic_setup": True}
        assert job._args[:3] == ["-m", "scripts.experiment_obstruction_architectures", "--workspace"]
        assert job._args[4:8] == ["--candidate", "current-mild", "--reference-report", str(report)]
        assert dialog._table.item(1, 2).text() == "1 / 45"
    finally:
        dialog.close()
        app.processEvents()


def test_obstruction_live_test_refuses_artifact_that_does_not_match_result(tmp_path, monkeypatch) -> None:
    window = SimpleNamespace(_calibration_result=object(), _latest_frame=object())
    tools = whole_board_tools.WholeBoardVisionTools.__new__(whole_board_tools.WholeBoardVisionTools)
    tools.window = window
    live_test = MagicMock()
    model = MagicMock(model_digest="actual")
    loader = MagicMock(return_value=model)
    warning = MagicMock()
    monkeypatch.setattr(tools, "_run_live_test", live_test)
    monkeypatch.setattr("src.chess_camera.obstruction_ai.ObstructionAiModel", loader)
    monkeypatch.setattr(QMessageBox, "warning", warning)
    artifact = tmp_path / "variant.onnx"

    tools.test_obstruction(artifact, expected_digest="wrong")
    warning.assert_called_once()
    live_test.assert_not_called()
    tools.test_obstruction(artifact, expected_digest="actual")
    loader.assert_called_with(artifact)
    live_test.assert_called_once()


def test_obstruction_model_selection_persists_only_after_loading(tmp_path, monkeypatch) -> None:
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    window = MagicMock()
    window._settings = settings
    window._vision_tools.board_operation_in_progress.return_value = False
    window._vision_tools.obstruction_comparison_active = False
    window._pending_lichess_local_move = None
    window._reconciliation_requested = False
    window._offline_restore_requested = False
    window._obstruction_model_path = ""
    model = object()
    loader = MagicMock(side_effect=[ValueError("incompatible artifact"), model])
    monkeypatch.setattr(camera_app, "load_evaluated_obstruction_model", loader)
    path = str(tmp_path / "candidate.onnx")

    with pytest.raises(ValueError, match="incompatible artifact"):
        camera_app.CameraWindow._select_obstruction_model(window, path, "digest")
    assert window._obstruction_model_path == ""
    assert not settings.contains(camera_app._OBSTRUCTION_MODEL_PATH_SETTING)

    camera_app.CameraWindow._select_obstruction_model(window, path, "digest")
    assert window._obstruction_ai.model is model
    assert window._obstruction_blocking
    assert window._obstruction_frame is window._latest_frame
    assert settings.value(camera_app._OBSTRUCTION_MODEL_PATH_SETTING) == path
    assert settings.value(camera_app._OBSTRUCTION_MODEL_DIGEST_SETTING) == "digest"

    camera_app.CameraWindow._select_obstruction_model(window, "", "")
    assert window._obstruction_ai is None
    assert settings.value(camera_app._OBSTRUCTION_MODEL_PATH_SETTING) == ""
    assert loader.call_count == 2
    window._toggle_lichess_connection.assert_not_called()
    window._activate_board_setup_mode.assert_not_called()


def test_board_evaluation_retains_pilot_results_without_installing_models(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    parent._settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    parent._settings.setValue(whole_board_tools._BOARD_EVALUATION_WORKSPACE_SETTING, str(tmp_path))
    pilot_arm = {
        "clean": {"overall": {
            "exact_boards": 3, "full_boards": 4, "false_empty": 1, "false_occupied": 0,
            "uncertain": 2, "trusted_squares": 256,
            "colour_correct_full_coverage": 4, "colour_eligible": 4,
        }},
        "stress": {"overall": {"exact_boards": 5, "full_boards": 8}},
    }
    (tmp_path / "pilot-report.json").write_text(json.dumps({
        "results": {"A-control": pilot_arm, "B-jitter": pilot_arm}
    }), encoding="utf-8")
    tools = SimpleNamespace(
        window=parent, board_experiment_ready=MagicMock(return_value=True),
        _run_board_experiment=MagicMock(),
    )
    dialog = whole_board_tools._BoardEvaluationDialog(tools)
    try:
        dialog.show()
        app.processEvents()
        assert dialog.isMaximized()
        assert dialog.windowFlags() & Qt.WindowType.WindowMaximizeButtonHint
        table = dialog._table
        assert table.rowCount() == 1 + len(whole_board_tools.CANDIDATES)
        assert table.item(1, 3).text() == "1.2 (3/256)"
        assert table.item(1, 4).text() == "--"
        assert table.item(1, 5).text() == "--"
        assert table.item(1, 6).text() == "3/4"
        assert table.item(2, 7).text() == "5/8"
        assert table.item(1, 8).text().splitlines() == [
            "Clean:", "missed 1 (25.0%)", "false 0 (0.0%)", "uncertain 2 (0.8%)",
        ]
        assert "per 100 reviewed squares" in table.item(0, 3).text()
        assert all(
            table.item(0, column).text() and not table.horizontalHeaderItem(column).toolTip()
            for column in range(table.columnCount())
        )
        dialog.showNormal()
        for width in (1024, 1440):
            dialog.resize(width, 600)
            app.processEvents()
            assert table.horizontalHeader().length() == table.viewport().width()
        assert table.rowHeight(1) >= 4 * table.fontMetrics().height()
        assert not dialog._evaluate_all.isEnabled()

        (tmp_path / "dataset").mkdir()
        (tmp_path / "pilot-report.json").rename(tmp_path / "report.json")
        dialog._refresh()
        assert table.item(1, 2).text() == "Ready to export"
        assert table.item(1, 6).text() == "3/4"
        assert table.item(3, 2).text() == "Ready to train"
        button = table.cellWidget(3, table.columnCount() - 1)
        assert isinstance(button, QPushButton) and button.isEnabled()
        button.click()
        tools.board_experiment_ready.assert_called_once_with(
            "Board Recognition evaluation", automatic_setup=True,
        )
        assert tools._run_board_experiment.call_args.kwargs == {"automatic_setup": True}
        job = tools._run_board_experiment.call_args.args[0]
        assert job._args == [
            "-m", "scripts.evaluate_board_candidate", "--workspace",
            str(tmp_path.with_name(f"{tmp_path.name}-phase2")),
            "--candidate", "residual-none", "--pilot-workspace", str(tmp_path),
        ]
        assert not dialog._evaluate_all.isEnabled()
    finally:
        dialog.close()
        parent.close()
        app.processEvents()


@pytest.mark.parametrize("second_scope", [None, "partial", "complete"])
def test_board_evaluation_shows_shared_timing_scope_once(tmp_path, second_scope) -> None:
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    parent._settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    parent._settings.setValue(whole_board_tools._BOARD_EVALUATION_WORKSPACE_SETTING, str(tmp_path))
    rows = {
        candidate: {
            "artifact_digest": candidate, "seed": 17, "accuracy": {},
            "timing": {"scope": scope, "median_ms": 4.0, "p95_ms": 5.0},
        }
        for candidate, scope in (
            ("current-512-none", "partial"), ("current-512-mild", second_scope),
        )
        if scope is not None
    }
    (tmp_path / "results.json").write_text(json.dumps({
        "schema_version": 1, "rows": rows, "repeat_rows": {},
    }), encoding="utf-8")
    dialog = whole_board_tools._BoardEvaluationDialog(SimpleNamespace(window=parent))
    try:
        table = dialog._table
        note = "Rectification excluded"
        assert (note in table.item(0, 5).text()) == (second_scope != "complete")
        expected = "4.0 / 5.0 ms"
        assert table.item(1, 5).text() == (
            f"{expected}\n{note}" if second_scope == "complete" else expected
        )
        assert table.item(2, 5).text() == (expected if second_scope is not None else "--")
    finally:
        dialog.close()
        parent.close()
        app.processEvents()


def test_stable_occupancy_labels_only_confident_current_piece_colours() -> None:
    frame, grid = camera_frame_and_grid()
    model = MagicMock(occupancy_threshold=0.5, occupancy_uncertainty=0.1, colour_confidence_threshold=0.8)
    occupancy = np.zeros((8, 8), dtype=np.float32)
    occupancy[0, :4] = 0.95
    latest = occupancy.copy()
    latest[0, 3] = 0.5
    white = np.full((8, 8), 0.95, dtype=np.float32)
    white[0, 1:3] = (0.05, 0.5)
    model.predict.side_effect = [
        BoardProbabilities(occupancy, white), BoardProbabilities(occupancy, white),
        BoardProbabilities(latest, white),
    ]
    detector = BoardRecognitionDetector(model=model)
    detector.observe(frame, grid)
    detector.observe(frame, grid)
    result = detector.observe(frame, grid).result
    assert result is not None
    assert result.occupied_squares == frozenset((0, col) for col in range(4))
    assert result.piece_colours == {(0, 0): "white", (0, 1): "black"}


@pytest.mark.parametrize("colour_threshold", [0.49, 0.5, 0.8])
@pytest.mark.parametrize("input_size", [384, 512])
def test_board_model_returns_spatial_heads_and_detector_stabilizes(
    tmp_path,
    monkeypatch,
    colour_threshold: float,
    input_size: int,
) -> None:
    model_path = tmp_path / "board.onnx"
    model_bytes = b"board model"
    model_path.write_bytes(model_bytes)
    model_path.with_suffix(".json").write_text(json.dumps({
        "schema_version": 1,
        "input_size": input_size,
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
            assert value.shape == (1, 3, input_size, input_size)

        def getUnconnectedOutLayersNames(self):
            return ("occupancy", "white")

        def forward(self, _names):
            occupancy = np.full((1, 1, 8, 8), -3.0, np.float32)
            occupancy[0, 0, 0, 0] = 3.0
            return occupancy, np.full((1, 1, 8, 8), 3.0, np.float32)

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

    published = tmp_path / "board-test" / ("1-" + "a" * 32) / model_path.name
    published.parent.mkdir(parents=True)
    model_path.rename(published)
    model_path.with_suffix(".json").rename(published.with_suffix(".json"))
    model_path.with_suffix(".active").write_text(f"{published.parent.name}\n", encoding="ascii")
    monkeypatch.setattr("src.chess_camera.board_recognition.DEFAULT_MODEL_PATH", model_path)
    colours = ReferenceMoveTracker().classify_piece_colors(frame, grid, 0, {(0, 0)})
    assert colours[(0, 0)].label == "white"
    assert BoardRecognitionDetector().model.model_digest == model.model_digest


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
    tools.collect_gameplay_occupation = False
    tools.session_id = "game"
    tools.board_id = 1
    tools.piece_set_id = 2

    position = {(0, 0): "K", (0, 1): "k"}
    for _index in range(10):
        tools.capture_gameplay_position(position)
    tools.board_dataset.save_board_capture.assert_not_called()
    tools.window._occupancy_detector.model.predict.assert_not_called()

    tools.collect_gameplay_occupation = True
    for _index in range(10):
        tools.capture_gameplay_position(position)

    tools.board_dataset.save_board_capture.assert_called_once()
    call = tools.board_dataset.save_board_capture.call_args
    assert call.args[0] is canonical
    assert call.kwargs["capture_type"] == "gameplay"
    assert call.kwargs["metadata"]["move_number"] == 20
    assert call.kwargs["training_mask"][:2] == [colour_threshold == 0.5, False]
    assert all(call.kwargs["training_mask"][2:])
    tools.board_dataset.save_prediction.assert_called_once()
