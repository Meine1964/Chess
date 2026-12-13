from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.chess_camera.board_recognition import BoardProbabilities, BoardRecognitionDetector
from src.chess_camera.camera_app import CameraWindow
from src.chess_camera.chess_position import standard_position
from src.chess_camera.legal_game import LegalGame
from src.chess_camera.live_gameplay_telemetry import LiveGameplayTelemetry, query_live_gameplay
from src.chess_camera.reference_move_tracker import ReferenceMoveTracker, ReferenceTrackerUpdate


def test_live_timing_excludes_blocked_intervals_and_idle_windows(tmp_path, monkeypatch):
    path = tmp_path / "measurements.sqlite3"
    telemetry = LiveGameplayTelemetry(path)
    window = SimpleNamespace(
        _live_gameplay_telemetry=telemetry,
        _occupancy_detector=SimpleNamespace(loaded_model_digest="model"),
        _lichess_game_controller=None,
        _game_mode="offline-game",
        _legal_game=LegalGame(),
        _piece_synchronizer=SimpleNamespace(position=standard_position()),
    )

    now = 0
    monkeypatch.setattr("src.chess_camera.live_gameplay_telemetry.monotonic", lambda: now)

    def update(at, state, **kwargs):
        nonlocal now
        now = at
        window._latest_frame = object()
        started = telemetry.begin_tick()
        CameraWindow._live_gameplay_tracker_update(
            window, ReferenceTrackerUpdate(state, None, "", **kwargs), at,
        )
        telemetry.finish_tick(started)

    update(0, "settling")
    update(600, "watching")
    update(900, "candidate")
    update(901, "waiting-for-clear")
    update(905, "candidate")
    # No verification was eligible while the projector was settling.
    now = 906
    started = telemetry.begin_tick()
    telemetry.finish_tick(started)
    update(920, "accepted")
    telemetry.accept("ordinary", at=920.5)

    summary = query_live_gameplay("model", path=path)
    assert summary.skipped.accepted_moves == 1
    assert summary.skipped.median_seconds == summary.skipped.p95_seconds == 2.5
    assert summary.skipped.eligible_frames == 3
    assert summary.skipped.verification_retries == 2
    assert summary.ai.median_seconds is None
    assert summary.reviewed_moves is summary.missed_moves is summary.wrong_acceptances is None


def test_live_lichess_uses_local_acceptance_and_persists_head_usage(tmp_path, monkeypatch):
    telemetry = LiveGameplayTelemetry(tmp_path / "measurements.sqlite3")
    window = SimpleNamespace(
        _live_gameplay_telemetry=telemetry,
        _occupancy_detector=SimpleNamespace(loaded_model_digest="model"),
        _lichess_game_controller=SimpleNamespace(
            game_id="game", physical_position=standard_position(), expected_signature=None,
        ),
        _latest_frame=object(),
        _begin_lichess_local_move_submission=Mock(return_value=True),
    )
    CameraWindow._live_gameplay_frame(window, 10)
    telemetry.occupancy_prediction(4)
    move = ((6, 4), (4, 4))
    CameraWindow._live_gameplay_tracker_update(
        window, ReferenceTrackerUpdate(
            "accepted", move, "", occupancy_head_used=True,
            colour_model_digest="model", uncertain_colour_predictions=2,
        ), 10,
    )
    monkeypatch.setattr("src.chess_camera.camera_app.monotonic", lambda: 10.25)
    result = LegalGame().apply_move(*move)
    CameraWindow._submit_live_tracked_lichess_move(
        window, telemetry, "ordinary", move, result.uci, result,
    )

    window._begin_lichess_local_move_submission.assert_called_once_with(move, result.uci, result)
    summary = query_live_gameplay(
        "model", path=telemetry.path, mode="lichess", game_id="game", move_kind="ordinary",
    )
    assert summary.ai.accepted_moves == 1
    assert summary.ai.median_seconds == 0.25
    assert summary.ai.eligible_frames == summary.ai.occupancy_moves == summary.ai.colour_moves == 1
    assert summary.ai.uncertain_occupancy_predictions == 4
    assert summary.ai.uncertain_colour_predictions == 2
    assert summary.skipped.accepted_moves == 0
    assert query_live_gameplay("other-model", path=telemetry.path).ai.accepted_moves == 0
    assert query_live_gameplay("model", path=telemetry.path, mode="offline").ai.accepted_moves == 0


def test_only_independently_reviewed_moves_enter_error_denominator(tmp_path):
    telemetry = LiveGameplayTelemetry(tmp_path / "measurements.sqlite3")
    for accepted in ("e2e4", None, "e2e3"):
        telemetry.record_reviewed_move(
            "model", "lichess", "game", "ordinary",
            expected_uci="e2e4", accepted_uci=accepted, observation_seconds=5,
        )
    with pytest.raises(ValueError):
        telemetry.record_reviewed_move(
            "model", "lichess", "game", "ordinary",
            expected_uci="e2e4", accepted_uci=None, observation_seconds=0,
        )
    summary = query_live_gameplay("model", path=telemetry.path)
    assert (summary.reviewed_moves, summary.missed_moves, summary.wrong_acceptances) == (3, 1, 1)
    assert summary.ai.accepted_moves == summary.skipped.accepted_moves == 0


def test_tracker_uses_same_predictor_as_occupancy_after_selection(monkeypatch):
    class Model:
        occupancy_threshold = 0.5
        occupancy_uncertainty = 0.1
        colour_confidence_threshold = 0.8
        model_digest = "model"

        def predict(self, canonical):
            return BoardProbabilities(np.full((8, 8), 0.5, np.float32), np.ones((8, 8), np.float32))

    frame = np.zeros((10, 10, 3), np.uint8)
    grid = np.zeros((9, 9, 2), np.float32)
    monkeypatch.setattr(
        "src.chess_camera.board_recognition.canonical_board_image", lambda *_: frame,
    )
    detector = BoardRecognitionDetector()
    assert detector.loaded_model_digest is None
    tracker = ReferenceMoveTracker()
    model = Model()
    detector.set_model(model)
    tracker.set_board_recognition_model(model)
    detector.observe(frame, grid)
    assert detector.loaded_model_digest == model.model_digest
    assert detector.latest_uncertain_predictions == 64
    assert tracker.classify_piece_colors(frame, grid, 0, {(0, 0)})[(0, 0)].label == "white"
