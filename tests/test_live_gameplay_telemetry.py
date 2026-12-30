import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.chess_camera.board_recognition import BoardProbabilities, BoardRecognitionDetector
from src.chess_camera.camera_app import CameraWindow
from src.chess_camera.chess_position import standard_position
from src.chess_camera.legal_game import LegalGame
from src.chess_camera.live_gameplay_telemetry import (
    LiveGameplayTelemetry,
    query_live_gameplay,
    query_offline_timing,
)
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


def test_live_lichess_waits_for_authority_and_persists_head_usage(tmp_path, monkeypatch):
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
    assert query_live_gameplay(
        "model", path=telemetry.path, mode="lichess", game_id="game",
    ).ai.accepted_moves == 0
    assert window._pending_lichess_telemetry_move_kind == "ordinary"
    assert window._pending_lichess_telemetry_accepted_at == 10.25
    telemetry.accept(
        window._pending_lichess_telemetry_move_kind,
        at=window._pending_lichess_telemetry_accepted_at,
        uci=result.uci,
        san=result.san,
    )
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


def test_rejected_lichess_submission_is_unresolved_not_accepted(tmp_path):
    telemetry = LiveGameplayTelemetry(tmp_path / "measurements.sqlite3")
    position = standard_position()
    frame = object()
    telemetry.begin_tick()
    telemetry.frame(
        model_digest="model",
        mode="lichess",
        game="game",
        position=position,
        frame=frame,
        at=10,
    )
    telemetry.tracker_update(
        "accepted",
        at=10.25,
        seconds=0,
        decision_details={"uci": "e2e4"},
        message="Move e2-e4 accepted.",
    )

    telemetry.discard(
        reason="lichess-submission-rejected",
        at=10.5,
        message="The game has ended.",
    )

    assert query_live_gameplay(
        "model",
        path=telemetry.path,
        mode="lichess",
        game_id="game",
    ).skipped.accepted_moves == 0
    with sqlite3.connect(telemetry.path) as connection:
        unresolved = connection.execute(
            """
            SELECT end_reason, last_message
            FROM unresolved_attempts
            WHERE mode = 'lichess' AND game_id = 'game'
            """
        ).fetchone()
    assert unresolved == (
        "lichess-submission-rejected",
        "The game has ended.",
    )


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


def test_existing_telemetry_schema_migrates_without_losing_rows(tmp_path):
    path = tmp_path / "measurements.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute("""
            CREATE TABLE accepted_moves (
                model_digest TEXT, mode TEXT, game_id TEXT, move_kind TEXT,
                recorded_at TEXT, seconds REAL, eligible_frames INTEGER,
                occupancy_used INTEGER, colour_used INTEGER, uncertain_occupancy INTEGER,
                uncertain_colour INTEGER, verification_retries INTEGER
            )
        """)
        connection.execute(
            "INSERT INTO accepted_moves VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("old", "offline", "game", "ordinary", "2026-01-01", 1.0, 3, 0, 0, 0, 0, 0),
        )
    telemetry = LiveGameplayTelemetry(path)
    telemetry.frame(
        model_digest="new", mode="offline", game=LegalGame(),
        position=standard_position(), frame=object(), at=1,
    )
    telemetry.accept("ordinary", at=2, uci="e2e4", san="e4")

    with sqlite3.connect(path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT model_digest, uci, san, state_counts, "
            "recognition_wall_seconds, promotion_selection_seconds "
            "FROM accepted_moves ORDER BY rowid"
        ).fetchall()
    assert tuple(rows[0]) == ("old", None, None, "{}", None, None)
    assert tuple(rows[1]) == ("new", "e2e4", "e4", "{}", 1.0, None)


def test_profile_records_wall_active_state_and_move_identity(tmp_path):
    telemetry = LiveGameplayTelemetry(tmp_path / "measurements.sqlite3")
    game = LegalGame()
    first_frame = object()
    telemetry.frame(
        model_digest="model", mode="offline", game=game,
        position=game.position, frame=first_frame, at=1,
    )
    telemetry.tracker_update("activity", at=1, seconds=0.01)
    telemetry.block_frame(1)
    telemetry.frame(
        model_digest="model", mode="offline", game=game,
        position=game.position, frame=object(), at=2,
    )
    telemetry.tracker_update(
        "candidate", at=2, seconds=0.02,
        decision_details={"verification": "geometry-only", "uci": "e2e4"},
    )
    telemetry.verification()
    telemetry.occupancy_processing(0.03)
    telemetry.accept("ordinary", at=2.5, uci="e2e4", san="e4")

    game_id, rows = query_offline_timing(path=telemetry.path)
    assert game_id == telemetry.offline_game_id
    assert len(rows) == 1
    timing = rows[0]
    assert (timing.uci, timing.san) == ("e2e4", "e4")
    assert timing.seconds == 0.5
    assert timing.wall_seconds == 1.5
    assert timing.recognition_wall_seconds == 1.5
    assert timing.promotion_selection_seconds is None
    assert timing.eligible_frames == 1
    assert timing.state_counts == {"activity": 1, "candidate": 1}
    with sqlite3.connect(telemetry.path) as connection:
        details = connection.execute(
            "SELECT decision_details FROM accepted_moves"
        ).fetchone()[0]
    assert json.loads(details) == {"uci": "e2e4", "verification": "geometry-only"}


def test_profile_persists_scheduler_obstruction_and_display_timing(tmp_path):
    telemetry = LiveGameplayTelemetry(tmp_path / "measurements.sqlite3")
    telemetry.scheduler_observation(
        sequence=7,
        frame_age_seconds=0.012,
        start_interval_seconds=0.081,
        processing_seconds=0.063,
        coalesced_frames=2,
    )
    telemetry.obstruction_observation(
        decision="clear",
        probability=0.1,
        inference_seconds=0.009,
        blocking=True,
        clear_count=2,
        clear_duration_ms=81,
        observation_gap_ms=80,
        reset_reason=None,
    )
    game = LegalGame()
    telemetry.frame(
        model_digest="model",
        mode="offline",
        game=game,
        position=game.position,
        frame=object(),
        at=1,
    )
    telemetry.processing_stage("obstruction", 0.01)
    telemetry.accept("ordinary", at=2, uci="e2e4", san="e4")
    telemetry.mark_ui_updated(at=2.12)
    telemetry.mark_projector_requested(at=2.19)

    with sqlite3.connect(telemetry.path) as connection:
        row = connection.execute(
            """
            SELECT scheduler_details, obstruction_details, stage_seconds,
                   ui_update_seconds, projector_request_seconds
            FROM accepted_moves
            """
        ).fetchone()

    scheduler = json.loads(row[0])
    obstruction = json.loads(row[1])
    assert scheduler == [{
        "coalesced_frames": 2,
        "frame_age_ms": 12.0,
        "processing_ms": 63.0,
        "sequence": 7,
        "start_interval_ms": 81.0,
    }]
    assert obstruction == [{
        "blocking": True,
        "clear_count": 2,
        "clear_duration_ms": 81,
        "decision": "clear",
        "inference_ms": 9.0,
        "observation_gap_ms": 80,
        "probability": 0.1,
        "reset_reason": None,
    }]
    assert json.loads(row[2]) == {"obstruction": 0.01}
    assert row[3] == pytest.approx(0.12)
    assert row[4] == pytest.approx(0.19)


def test_unresolved_attempt_notifies_evidence_collector(tmp_path):
    reasons = []
    telemetry = LiveGameplayTelemetry(
        tmp_path / "measurements.sqlite3",
        on_unresolved=reasons.append,
    )
    game = LegalGame()
    telemetry.frame(
        model_digest="model",
        mode="offline",
        game=game,
        position=game.position,
        frame=object(),
        at=1,
    )
    telemetry.tracker_update(
        "candidate",
        at=1,
        seconds=0.01,
        decision_details={"uci": "e2e4"},
    )

    telemetry.discard(reason="candidate-changed", at=2)

    assert reasons == ["candidate-changed"]


def test_promotion_timing_separates_recognition_from_piece_selection(tmp_path):
    telemetry = LiveGameplayTelemetry(tmp_path / "measurements.sqlite3")
    game = LegalGame("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    telemetry.frame(
        model_digest="model", mode="offline", game=game,
        position=game.position, frame=object(), at=1,
    )
    telemetry.tracker_update("candidate", at=1, seconds=0.01)
    telemetry.start_promotion_selection(3)
    telemetry.accept("promotion", at=10, uci="a7a8q", san="a8=Q")

    _game_id, rows = query_offline_timing(path=telemetry.path)
    assert len(rows) == 1
    timing = rows[0]
    assert timing.seconds == 2
    assert timing.wall_seconds == 9
    assert timing.recognition_wall_seconds == 2
    assert timing.promotion_selection_seconds == 7


def test_changed_candidate_starts_new_timing_attempt(tmp_path):
    telemetry = LiveGameplayTelemetry(tmp_path / "measurements.sqlite3")
    game = LegalGame()
    first_frame = object()
    telemetry.frame(
        model_digest="model", mode="offline", game=game,
        position=game.position, frame=first_frame, at=1,
    )
    telemetry.tracker_update(
        "candidate", at=1, seconds=0.01,
        decision_details={"uci": "c8h3", "verification": "stable-unique-capture"},
    )
    telemetry.frame(
        model_digest="model", mode="offline", game=game,
        position=game.position, frame=object(), at=2,
    )
    telemetry.tracker_update(
        "candidate", at=2, seconds=0.01,
        decision_details={"uci": "c8h3", "verification": "stable-unique-capture"},
    )
    telemetry.frame(
        model_digest="model", mode="offline", game=game,
        position=game.position, frame=object(), at=3,
    )
    telemetry.tracker_update(
        "candidate", at=3, seconds=0.01,
        decision_details={"uci": "b7b5", "verification": "geometry-only"},
    )
    telemetry.accept("ordinary", at=3.5, uci="b7b5", san="b5")

    _game_id, rows = query_offline_timing(path=telemetry.path)
    assert len(rows) == 2
    unresolved, accepted = rows
    assert unresolved.outcome == "unresolved"
    assert unresolved.end_reason == "candidate-changed"
    assert unresolved.eligible_frames == 2
    assert accepted.outcome == "accepted"
    assert accepted.uci == "b7b5"
    assert accepted.seconds == accepted.wall_seconds == 0.5
    assert accepted.eligible_frames == 1
    with sqlite3.connect(telemetry.path) as connection:
        unresolved_details = connection.execute(
            "SELECT decision_details FROM unresolved_attempts"
        ).fetchone()[0]
    assert json.loads(unresolved_details)["uci"] == "c8h3"


def test_unresolved_attempt_is_persisted_once_but_settling_noise_is_not(tmp_path):
    telemetry = LiveGameplayTelemetry(tmp_path / "measurements.sqlite3")
    game = LegalGame()
    telemetry.frame(
        model_digest="model", mode="offline", game=game,
        position=game.position, frame=object(), at=1,
    )
    telemetry.tracker_update(
        "pending-castling", at=1, seconds=0.02,
        message="Waiting for castling evidence.",
    )
    telemetry.frame(
        model_digest="model", mode="offline", game=game,
        position=game.position, frame=object(), at=2,
    )
    telemetry.tracker_update("ambiguous", at=2, seconds=0.03)
    active = telemetry.active_offline_timing(at=3)
    assert active is not None
    assert active.outcome == "active"
    assert active.seconds == active.wall_seconds == 2
    assert active.last_message == "Waiting for castling evidence."
    telemetry.discard(reason="returned-to-watching", at=5)
    telemetry.discard(reason="duplicate", at=6)
    telemetry.frame(
        model_digest="model", mode="offline", game=game,
        position=game.position, frame=object(), at=7,
    )
    telemetry.tracker_update("settling", at=7, seconds=0.01)
    telemetry.discard(reason="returned-to-watching", at=8)

    game_id, rows = query_offline_timing(path=telemetry.path)
    assert game_id == telemetry.offline_game_id
    assert len(rows) == 1
    timing = rows[0]
    assert timing.outcome == "unresolved"
    assert timing.end_reason == "returned-to-watching"
    assert timing.last_message == "Waiting for castling evidence."
    assert timing.seconds == timing.wall_seconds == 4
    assert timing.recognition_wall_seconds == 4
    assert timing.promotion_selection_seconds is None
    assert timing.eligible_frames == 2
    assert timing.state_counts == {"pending-castling": 1, "ambiguous": 1}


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
