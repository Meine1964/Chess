from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest

from src.chess_camera.camera_app import (
    CameraWindow,
    _accepted_position_message,
    _can_abort_lichess_game,
    _can_start_new_lichess_game,
    _current_lichess_game_text,
    _displayed_lichess_clock_state,
    _FreshFrameDispatcher,
    _format_san_move_history,
    _format_lichess_clock,
    _format_projected_lichess_clock,
    _illegal_correction_message,
    _lichess_board_state,
    _lichess_game_information,
    _lichess_game_state_message,
    _lichess_polling_snapshot_message,
    _lichess_turn_indicator_state,
    _lichess_token_configuration_message,
    _ongoing_game_label,
    _physical_promotion_edge,
    _projected_turn_player,
    _reference_tracking_status_message,
    _turn_indicator_state,
    _inferred_offline_game_for_source,
)
from src.chess_camera.chess_position import standard_position
from src.chess_camera.legal_game import LegalGame, SanMove
from src.chess_camera.lichess_client import (
    LichessGameFull,
    LichessGameState,
    LichessPlayer,
    LichessPollingSnapshot,
    OngoingGame,
    PlayerColor,
)
from src.chess_camera.lichess_game_controller import LichessGameController
from src.chess_camera.offline_clock import OfflineClock
from src.chess_camera.reference_move_tracker import (
    ReferenceTrackerState,
    ReferenceTrackerUpdate,
)


def test_turn_indicator_is_hidden_in_diagnostic_mode() -> None:
    assert _turn_indicator_state("diagnostic", LegalGame()) is None


def test_fresh_frame_dispatcher_coalesces_to_newest_pending_frame() -> None:
    scheduled: list[tuple[int, Callable[[], None]]] = []
    processed = []
    dispatcher = _FreshFrameDispatcher(
        processed.append,
        lambda delay, callback: scheduled.append((delay, callback)),
    )

    dispatcher.offer(1)
    dispatcher.offer(2)
    dispatcher.offer(3)

    assert len(scheduled) == 1
    delay, callback = scheduled.pop()
    assert delay == 0
    callback()
    assert processed == [3]


def test_fresh_frame_dispatcher_reports_frame_cadence_and_coalescing() -> None:
    scheduled: list[tuple[int, Callable[[], None]]] = []
    observed = []
    now = [1.0]

    def process(sequence: int) -> None:
        assert sequence == 3
        now[0] = 1.03

    dispatcher = _FreshFrameDispatcher(
        process,
        lambda delay, callback: scheduled.append((delay, callback)),
        clock=lambda: now[0],
        observe=observed.append,
    )
    dispatcher.offer(1)
    dispatcher.offer(2)
    dispatcher.offer(3)
    now[0] = 1.01

    _delay, callback = scheduled.pop()
    callback()

    assert len(observed) == 1
    timing = observed[0]
    assert timing.sequence == 3
    assert timing.frame_age_seconds == pytest.approx(0.01)
    assert timing.start_interval_seconds is None
    assert timing.processing_seconds == pytest.approx(0.02)
    assert timing.coalesced_frames == 2


def test_fresh_frame_dispatcher_retains_offer_during_processing() -> None:
    scheduled: list[tuple[int, Callable[[], None]]] = []
    processed = []
    dispatcher: _FreshFrameDispatcher
    now = [0.0]

    def process(sequence: int) -> None:
        processed.append(sequence)
        dispatcher.offer(sequence + 1)
        dispatcher.offer(sequence + 2)

    dispatcher = _FreshFrameDispatcher(
        process,
        lambda delay, callback: scheduled.append((delay, callback)),
        clock=lambda: now[0],
    )
    dispatcher.offer(4)

    delay, callback = scheduled.pop()
    assert delay == 0
    callback()
    assert processed == [4]
    assert len(scheduled) == 1
    delay, callback = scheduled.pop()
    assert delay == 67
    dispatcher.stop()
    callback()
    assert processed == [4]


def test_fresh_frame_dispatcher_adds_no_delay_after_slow_processing() -> None:
    scheduled: list[tuple[int, Callable[[], None]]] = []
    processed = []
    now = [0.0]
    dispatcher: _FreshFrameDispatcher

    def process(sequence: int) -> None:
        processed.append(sequence)
        if sequence == 1:
            now[0] = 0.15
            dispatcher.offer(2)

    dispatcher = _FreshFrameDispatcher(
        process,
        lambda delay, callback: scheduled.append((delay, callback)),
        clock=lambda: now[0],
    )
    dispatcher.offer(1)

    _delay, callback = scheduled.pop()
    callback()

    delay, callback = scheduled.pop()
    assert delay == 0
    callback()
    assert processed == [1, 2]


def test_fresh_frame_dispatcher_uses_current_dynamic_interval() -> None:
    scheduled: list[tuple[int, Callable[[], None]]] = []
    processed = []
    interval = [67]
    dispatcher: _FreshFrameDispatcher

    def process(sequence: int) -> None:
        processed.append(sequence)
        if sequence == 1:
            interval[0] = 34
            dispatcher.offer(2)
        elif sequence == 2:
            interval[0] = 67
            dispatcher.offer(3)

    dispatcher = _FreshFrameDispatcher(
        process,
        lambda delay, callback: scheduled.append((delay, callback)),
        minimum_start_interval_milliseconds=lambda: interval[0],
        clock=lambda: 0,
    )
    dispatcher.offer(1)

    _delay, callback = scheduled.pop()
    callback()
    delay, callback = scheduled.pop()
    assert delay == 34
    callback()
    delay, _callback = scheduled.pop()
    assert delay == 67
    assert processed == [1, 2]


def test_fresh_frame_interval_is_faster_for_obstruction_and_offline_confirmation() -> None:
    from types import SimpleNamespace

    window: Any = SimpleNamespace(
        _continuous_calibration=SimpleNamespace(gameplay_ready=True),
        _game_mode="offline-game",
        _lichess_game_controller=None,
        _obstruction_ai=object(),
        _obstruction_blocking=True,
        _reference_move_tracker=SimpleNamespace(last_state="watching"),
        _calibration_result=object(),
        _camera_geometry_ready=True,
        _alignment_monitor=SimpleNamespace(output_mode="black"),
        _calibrator=SimpleNamespace(active=False),
        _exclusive_board_diagnostic_active=False,
    )

    assert CameraWindow._fresh_frame_start_interval_milliseconds(window) == 34
    window._obstruction_blocking = False
    window._reference_move_tracker.last_state = "settling"
    assert CameraWindow._fresh_frame_start_interval_milliseconds(window) == 34
    window._reference_move_tracker.last_state = "candidate"
    assert CameraWindow._fresh_frame_start_interval_milliseconds(window) == 34
    window._continuous_calibration.gameplay_ready = False
    assert CameraWindow._fresh_frame_start_interval_milliseconds(window) == 67
    window._continuous_calibration.gameplay_ready = True
    window._reference_move_tracker.last_state = "accepted"
    assert CameraWindow._fresh_frame_start_interval_milliseconds(window) == 67
    window._reference_move_tracker.last_state = "candidate"
    window._game_mode = "lichess"
    window._lichess_game_controller = object()
    assert CameraWindow._fresh_frame_start_interval_milliseconds(window) == 67
    window._obstruction_blocking = True
    window._game_mode = "diagnostic"
    window._lichess_game_controller = None
    assert CameraWindow._fresh_frame_start_interval_milliseconds(window) == 67


def test_obstruction_gate_requires_frames_and_clear_duration() -> None:
    from src.chess_camera.obstruction_ai import ObstructionClearGate

    gate = ObstructionClearGate()

    assert gate.observe("clear", observed_at=1.00)
    assert gate.observe("clear", observed_at=1.22)
    assert gate.observe("clear", observed_at=1.44)
    assert not gate.observe("clear", observed_at=1.66)
    assert gate.observe("unknown", observed_at=1.70)
    assert gate.observe("clear", observed_at=2.10)
    assert gate.observe("clear", observed_at=2.32)
    assert gate.observe("clear", observed_at=2.54)
    assert not gate.observe("clear", observed_at=2.76)
    assert gate.latest is not None
    assert gate.latest.clear_count == 4
    assert gate.latest.clear_duration_ms == pytest.approx(660)
    assert gate.latest.observation_gap_ms == pytest.approx(220)
    assert gate.latest.reset_reason is None


def test_camera_awake_failures_are_visible_and_diagnostic() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    inhibitor = MagicMock()
    inhibitor.acquire.side_effect = OSError("request failed")
    status = MagicMock()
    status.text.return_value = "USB camera active."
    window: Any = SimpleNamespace(
        _camera_awake_inhibitor=inhibitor,
        _camera_status=status,
        _record_runtime_diagnostic=MagicMock(),
    )

    CameraWindow._acquire_camera_awake(window)

    assert "Windows may turn off the display" in status.setText.call_args.args[0]
    window._record_runtime_diagnostic.assert_called_once_with(
        "camera-awake-request-failed",
        "request failed",
    )

    inhibitor.release.side_effect = OSError("release failed")
    window._record_runtime_diagnostic.reset_mock()

    CameraWindow._release_camera_awake(window)

    assert "could not be released" in status.setText.call_args.args[0]
    window._record_runtime_diagnostic.assert_called_once_with(
        "camera-awake-release-failed",
        "release failed",
    )


def test_obstruction_gate_resets_after_missing_supported_camera_periods() -> None:
    from src.chess_camera.obstruction_ai import ObstructionClearGate

    gate = ObstructionClearGate()

    assert gate.observe("clear", observed_at=1.00)
    assert gate.observe("clear", observed_at=1.22)
    assert gate.observe("clear", observed_at=1.73)
    assert gate.latest is not None
    assert gate.latest.reset_reason == "observation-gap"
    assert gate.latest.clear_count == 1
    assert gate.observe("clear", observed_at=1.95)
    assert gate.observe("clear", observed_at=2.17)
    assert not gate.observe("clear", observed_at=2.39)


def test_san_move_history_pairs_white_and_black_moves() -> None:
    history = (
        SanMove(1, "white", "e4"),
        SanMove(1, "black", "e5"),
        SanMove(2, "white", "Nf3"),
    )

    assert _format_san_move_history(history) == (
        "1. e4 e5\n"
        "2. Nf3"
    )
    assert _format_san_move_history(
        history,
        continuous=True,
    ) == "1. e4 e5 2. Nf3"
    assert _format_san_move_history(
        (SanMove(12, "black", "Kf3"),)
    ) == "12... Kf3"


def test_move_history_refresh_uses_active_lichess_history() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    history = MagicMock()
    history.toPlainText.return_value = ""
    scrollbar = history.verticalScrollBar.return_value
    window = SimpleNamespace(
        _move_history=history,
        _latest_lichess_game=SimpleNamespace(
            game_id="game1",
            initial_fen="startpos",
            state=SimpleNamespace(moves=("e2e4", "e7e5")),
        ),
        _lichess_game_id="game1",
        _game_mode="offline-game",
        _legal_game=LegalGame(),
    )

    CameraWindow._refresh_move_history(window)

    history.setPlainText.assert_called_once_with("1. e4 e5")
    scrollbar.setValue.assert_called_once_with(scrollbar.maximum.return_value)


def test_move_history_layout_toggle_is_persisted() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    settings = MagicMock()
    window = SimpleNamespace(
        _settings=settings,
        _move_history=MagicMock(),
        _move_history_continuous=MagicMock(),
        _latest_lichess_game=None,
        _game_mode="offline-game",
        _legal_game=LegalGame(),
    )
    window._move_history.toPlainText.return_value = "No moves recorded."

    CameraWindow._move_history_layout_changed(window, True)

    settings.setValue.assert_called_once_with(
        "ui/move_history_continuous",
        True,
    )
    settings.sync.assert_called_once_with()


def test_physical_board_width_tracks_available_height() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    board = MagicMock()
    board.minimumWidth.return_value = 240
    board.height.return_value = 360
    board.width.return_value = 900
    window = SimpleNamespace(_board_widget=board)

    CameraWindow._fit_physical_board_width(window)

    board.setFixedWidth.assert_called_once_with(360)


def test_lichess_token_status_reports_environment_without_revealing_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LICHESS_TOKEN", "secret-token-value")

    configured = _lichess_token_configuration_message()

    assert configured == "LICHESS_TOKEN is configured in the environment."
    assert "secret-token-value" not in configured

    monkeypatch.setenv("LICHESS_TOKEN", "   ")

    assert _lichess_token_configuration_message() == (
        "LICHESS_TOKEN is not configured in the environment."
    )


def test_white_promotion_choices_follow_physical_rank_eight_edge() -> None:
    capture = ((1, 7), (0, 6))

    assert _physical_promotion_edge(capture, 0) == "top"
    assert _physical_promotion_edge(capture, 1) == "right"
    assert _physical_promotion_edge(capture, 2) == "bottom"
    assert _physical_promotion_edge(capture, 3) == "left"


def test_black_promotion_choices_follow_physical_rank_one_edge() -> None:
    capture = ((6, 7), (7, 6))

    assert _physical_promotion_edge(capture, 0) == "bottom"
    assert _physical_promotion_edge(capture, 1) == "left"
    assert _physical_promotion_edge(capture, 2) == "top"
    assert _physical_promotion_edge(capture, 3) == "right"


def test_projected_turn_dot_tracks_authoritative_player() -> None:
    from types import SimpleNamespace

    game = LegalGame()

    assert (
        _projected_turn_player(True, "offline-game", game, None) == "white"
    )
    game.apply_move((6, 4), (4, 4))
    assert (
        _projected_turn_player(True, "offline-game", game, None) == "black"
    )
    assert (
        _projected_turn_player(False, "offline-game", game, None) is None
    )
    assert _projected_turn_player(True, "diagnostic", game, None) is None
    lichess_state = SimpleNamespace(result="*", turn="black")
    assert (
        _projected_turn_player(
            True,
            "diagnostic",
            game,
            lichess_state,
        )
        == "black"
    )
    assert (
        _projected_turn_player(
            True,
            "diagnostic",
            game,
            lichess_state,
            "white",
        )
        == "white"
    )
    lichess_state.result = "1-0"
    assert (
        _projected_turn_player(
            True,
            "diagnostic",
            game,
            lichess_state,
        )
        is None
    )


def test_stable_menu_preferences_are_persisted() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock, call

    settings = MagicMock()
    window = SimpleNamespace(
        _settings=settings,
        _preferred_lichess_game_id="",
        _promotion_mode="auto-queen",
        _project_turn_indicator=True,
        _projector_window=MagicMock(),
        _update_projected_turn_indicator=MagicMock(),
    )

    CameraWindow._save_diagnostics_preference_changed(window, False)
    CameraWindow._remember_lichess_game_selection(window, "game1234")
    CameraWindow._set_promotion_mode(window, "select-promoted-piece")
    CameraWindow._set_project_turn_indicator(window, False)

    assert settings.setValue.call_args_list == [
        call("diagnostics/save_snapshots", False),
        call("lichess/selected_game_id", "game1234"),
        call("chess/promotion_mode", "select-promoted-piece"),
        call("chess/project_turn_indicator", False),
    ]
    assert settings.sync.call_count == 4
    assert window._preferred_lichess_game_id == "game1234"
    assert window._promotion_mode == "select-promoted-piece"
    assert window._project_turn_indicator is False
    window._update_projected_turn_indicator.assert_called_once_with()


def test_raw_camera_capture_uses_service_without_changing_preview() -> None:
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np

    frame = np.full((2, 3, 3), 17, dtype=np.uint8)
    device = MagicMock()
    device.description.return_value = "Test Camera"
    capture = MagicMock()
    capture.capture.return_value = Path("diagnostics/capture-1")
    window = SimpleNamespace(
        _latest_frame=frame,
        _devices=[device],
        _active_device_index=0,
        _raw_camera_capture=capture,
        _device_key=MagicMock(return_value="test-id"),
        _camera_status=MagicMock(),
    )

    CameraWindow._capture_raw_camera_frame(window)

    capture.capture.assert_called_once_with(
        frame,
        camera_name="Test Camera",
        camera_id="test-id",
    )
    window._camera_status.setText.assert_called_once_with(
        "Raw camera frame saved to diagnostics/capture-1."
    )


def test_raw_camera_capture_requires_an_available_frame() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    window = SimpleNamespace(
        _latest_frame=None,
        _camera_status=MagicMock(),
    )

    CameraWindow._capture_raw_camera_frame(window)

    window._camera_status.setText.assert_called_once_with(
        "No camera frame is available for a raw capture."
    )


def test_raw_camera_capture_reports_storage_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np

    device = MagicMock()
    device.description.return_value = "Test Camera"
    capture = MagicMock()
    capture.capture.side_effect = OSError("disk unavailable")
    show_message = MagicMock()
    monkeypatch.setattr(
        "src.chess_camera.camera_app._show_message",
        show_message,
    )
    window = SimpleNamespace(
        _latest_frame=np.zeros((2, 3, 3), dtype=np.uint8),
        _devices=[device],
        _active_device_index=0,
        _raw_camera_capture=capture,
        _device_key=MagicMock(return_value="test-id"),
        _camera_status=MagicMock(),
    )

    CameraWindow._capture_raw_camera_frame(window)

    window._camera_status.setText.assert_called_once_with(
        "Raw camera capture failed: disk unavailable"
    )
    show_message.assert_called_once_with(
        window,
        "Diagnostic capture failed",
        "disk unavailable",
    )


def test_created_ai_game_follows_exact_returned_id() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    connection_worker = MagicMock()
    window = SimpleNamespace(
        _pending_created_lichess_game_id=None,
        _remember_lichess_game_selection=MagicMock(),
        _lichess_worker=connection_worker,
        _lichess_status=MagicMock(),
        _record_runtime_diagnostic=MagicMock(),
    )

    CameraWindow._lichess_ai_game_created(window, "createdGame")

    assert window._pending_created_lichess_game_id == "createdGame"
    window._remember_lichess_game_selection.assert_called_once_with(
        "createdGame"
    )
    connection_worker.select_game.assert_called_once_with("createdGame")


@pytest.mark.parametrize(
    "handler_name",
    [
        "_lichess_ai_game_creation_rejected",
        "_lichess_ai_game_creation_uncertain",
    ],
)
def test_failed_ai_game_creation_restores_new_game_button(
    handler_name: str,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    window = SimpleNamespace(
        _pending_created_lichess_game_id="pendingGame",
        _lichess_status=MagicMock(),
        _record_runtime_diagnostic=MagicMock(),
        _lichess_ai_creation_thread=MagicMock(),
        _lichess_ai_creation_worker=MagicMock(),
        _start_new_lichess_game_button=MagicMock(),
        _latest_lichess_state=None,
        _close_pending=False,
    )

    getattr(CameraWindow, handler_name)(window, "Creation failed.")
    CameraWindow._lichess_ai_creation_finished(window)

    assert window._pending_created_lichess_game_id is None
    window._start_new_lichess_game_button.setEnabled.assert_called_once_with(
        True
    )


def test_finished_game_event_terminalizes_cached_started_state() -> None:
    from dataclasses import replace
    from types import SimpleNamespace

    from src.chess_camera.lichess_client import LichessGameFull, LichessPlayer

    started = LichessGameState(
        (),
        "unused",
        "white",
        0,
        0,
        0,
        0,
        "started",
        None,
        "*",
    )
    game = LichessGameFull(
        "game1234",
        "startpos",
        LichessPlayer("white", "White", None),
        LichessPlayer("black", "Black", None),
        started,
    )
    window = SimpleNamespace(
        _lichess_game_id="game1234",
        _latest_lichess_state=started,
        _latest_lichess_game=game,
    )

    CameraWindow._mark_lichess_game_finished(window, "game1234")

    expected = replace(started, status="finished")
    assert window._latest_lichess_state == expected
    assert window._latest_lichess_game.state == expected
    assert _can_start_new_lichess_game(window._latest_lichess_state)


def test_connected_status_enables_disconnect_button() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    window = SimpleNamespace(
        _lichess_disconnect_requested=False,
        _lichess_connection_button=MagicMock(),
        _lichess_status=MagicMock(),
        _latest_lichess_game=None,
        _lichess_clocks_available=False,
        _record_runtime_diagnostic=MagicMock(),
        _show_lichess_connected=lambda: CameraWindow._show_lichess_connected(
            window
        ),
    )

    CameraWindow._lichess_connection_status_changed(
        window,
        "Connected to Lichess by polling; waiting for a game.",
    )

    window._lichess_connection_button.setText.assert_called_once_with(
        "Disconnect"
    )
    window._lichess_connection_button.setEnabled.assert_called_once_with(
        True
    )


def test_polling_result_establishes_connected_button_state() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    window = SimpleNamespace(
        _show_lichess_connected=MagicMock(),
        _mark_lichess_game_finished=MagicMock(),
        _lichess_game_id=None,
        _latest_lichess_game=None,
        _preferred_lichess_game_id="",
        _last_lichess_game_prompt_ids=frozenset(),
        _lichess_game_selector=MagicMock(),
        _clear_lichess_game_information=MagicMock(),
        _start_new_lichess_game_button=MagicMock(),
        _lichess_ai_creation_thread=None,
        _pending_created_lichess_game_id=None,
        _rebuild_lichess_games_menu=MagicMock(),
        _lichess_worker=None,
    )

    CameraWindow._lichess_ongoing_games_received(window, ())

    window._show_lichess_connected.assert_called_once_with()


@pytest.mark.parametrize("waiting_status", [
    "Connected to Lichess by polling; waiting for a game.",
    "Connected to Lichess; waiting for an active game.",
])
def test_waiting_status_does_not_overwrite_time_forfeit(waiting_status: str) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    game = LichessGameFull(
        "timeout1",
        "unused",
        LichessPlayer("white", "Local", 1510),
        LichessPlayer("black", "Remote", 1490),
        LichessGameState(
            (),
            "unused",
            "white",
            0,
            610000,
            5000,
            5000,
            "outoftime",
            "black",
            "0-1",
        ),
    )
    window = SimpleNamespace(
        _show_lichess_connected=MagicMock(),
        _latest_lichess_game=game,
        _lichess_clocks_available=True,
        _lichess_status=MagicMock(),
        _record_runtime_diagnostic=MagicMock(),
    )

    CameraWindow._lichess_connection_status_changed(window, waiting_status)

    message = window._lichess_status.setText.call_args.args[0]
    assert "White lost on time; result 0-1" in message
    assert "waiting for" not in message


def test_no_ongoing_games_retains_terminal_game_information() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    terminal_game = LichessGameFull(
        "timeout1",
        "unused",
        LichessPlayer("white", "Local", 1510),
        LichessPlayer("black", "Remote", 1490),
        LichessGameState(
            (),
            "unused",
            "white",
            0,
            610000,
            5000,
            5000,
            "outoftime",
            "black",
            "0-1",
        ),
    )
    window = SimpleNamespace(
        _show_lichess_connected=MagicMock(),
        _mark_lichess_game_finished=MagicMock(),
        _lichess_game_id=terminal_game.game_id,
        _latest_lichess_game=terminal_game,
        _preferred_lichess_game_id=terminal_game.game_id,
        _last_lichess_game_prompt_ids=frozenset(),
        _lichess_game_selector=MagicMock(),
        _clear_lichess_game_information=MagicMock(),
        _start_new_lichess_game_button=MagicMock(),
        _lichess_ai_creation_thread=None,
        _pending_created_lichess_game_id=None,
        _rebuild_lichess_games_menu=MagicMock(),
        _lichess_worker=MagicMock(),
    )

    CameraWindow._lichess_ongoing_games_received(window, ())

    window._clear_lichess_game_information.assert_not_called()
    window._lichess_worker.select_game.assert_called_once_with(terminal_game.game_id)


def test_stale_poll_does_not_restart_clocks_after_timeout() -> None:
    from dataclasses import replace
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    game = LichessGameFull(
        "timeout1", "unused",
        LichessPlayer("white", "Local", None),
        LichessPlayer("black", "Remote", None),
        LichessGameState(
            (), "unused", "white", 0, 134_000, 0, 0, "outoftime", "black", "0-1",
        ),
    )
    window = SimpleNamespace(
        _latest_lichess_game=game,
        _update_lichess_board=MagicMock(),
        _update_lichess_game_information=MagicMock(),
    )
    stale = replace(game, state=replace(
        game.state, status="started", winner=None, result="*", white_time_ms=300_000,
    ))

    CameraWindow._lichess_game_event_received(window, LichessPollingSnapshot(stale, True))

    window._update_lichess_board.assert_not_called()
    window._update_lichess_game_information.assert_not_called()


def test_promotion_blackout_detects_choice_and_shows_confirmation() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import cv2
    import numpy as np

    from src.chess_camera.camera_app import _PendingPromotionSelection
    from src.chess_camera.promotion_selection import (
        promotion_choice_polygons,
    )

    grid = np.asarray(
        [
            [[100 + column * 50, 100 + row * 50] for column in range(9)]
            for row in range(9)
        ],
        dtype=np.float32,
    )
    polygons = promotion_choice_polygons(grid, "top")
    reference = np.full((600, 600, 3), 120, dtype=np.uint8)
    current = reference.copy()
    cv2.circle(current, (325, 75), 14, (20, 20, 20), -1)
    selection = _PendingPromotionSelection(
        ((1, 4), (0, 4)),
        "top",
        polygons,
        reference,
        stage="choices-blackout",
        generation=3,
    )
    window = SimpleNamespace(
        _pending_promotion_selection=selection,
        _latest_frame=current,
        _game_mode="lichess",
        _obstruction_blocks=MagicMock(return_value=False),
        _check_start_during_promotion_blackout=MagicMock(return_value=False),
        _show_promotion_confirmation=MagicMock(),
        _show_promotion_choices=MagicMock(),
        _record_runtime_diagnostic=MagicMock(),
        _fail_promotion_selection=MagicMock(),
    )

    CameraWindow._finish_promotion_blackout(window, 3)

    assert selection.piece == "r"
    window._show_promotion_confirmation.assert_called_once_with()


def test_projected_promotion_settling_does_not_consume_obstruction_state() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np

    detector = MagicMock()
    detector.observe.return_value = False
    window = SimpleNamespace(
        _pending_promotion_selection=SimpleNamespace(
            stage="confirmation",
            camera_polygons=np.zeros((4, 4, 2), dtype=np.float32),
            last_manipulation_frame=None,
            piece=None,
            quiet_probe_available=False,
        ),
        _latest_frame=np.zeros((20, 20, 3), dtype=np.uint8),
        _game_mode="lichess",
        _calibration_result=SimpleNamespace(),
        _obstruction_blocks=MagicMock(return_value=True),
        _promotion_activity_detector=detector,
        _occupancy_status=MagicMock(),
    )

    CameraWindow._update_promotion_selection(window)

    window._obstruction_blocks.assert_not_called()
    detector.observe.assert_called_once()
    window._occupancy_status.setText.assert_called_once_with(
        "Promotion choices remain projected during manipulation."
    )


@pytest.mark.parametrize("reselected", [True, False])
def test_promotion_confirmation_handles_reselection_or_cleared_choices(reselected: bool) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import cv2
    import numpy as np

    from src.chess_camera.camera_app import _PendingPromotionSelection
    from src.chess_camera.promotion_selection import (
        promotion_choice_polygons,
    )

    grid = np.asarray(
        [
            [[100 + column * 50, 100 + row * 50] for column in range(9)]
            for row in range(9)
        ],
        dtype=np.float32,
    )
    polygons = promotion_choice_polygons(grid, "top")
    reference = np.full((600, 600, 3), 120, dtype=np.uint8)
    current = reference.copy()
    if reselected:
        cv2.circle(current, (375, 75), 14, (20, 20, 20), -1)
    selection = _PendingPromotionSelection(
        ((1, 4), (0, 4)),
        "top",
        polygons,
        reference,
        stage="confirmation-blackout",
        piece="r",
        generation=4,
    )
    window = SimpleNamespace(
        _pending_promotion_selection=selection,
        _latest_frame=current,
        _game_mode="lichess",
        _obstruction_blocks=MagicMock(return_value=False),
        _check_start_during_promotion_blackout=MagicMock(return_value=False),
        _show_promotion_confirmation=MagicMock(),
        _promotion_activity_detector=MagicMock(),
        _reference_move_tracker=MagicMock(),
        _occupancy_detector=MagicMock(),
        _projector_status=MagicMock(),
        _record_runtime_diagnostic=MagicMock(),
        _fail_promotion_selection=MagicMock(),
    )

    CameraWindow._finish_promotion_blackout(window, 4)

    if reselected:
        assert selection.piece == "q"
        window._show_promotion_confirmation.assert_called_once_with()
    else:
        assert selection.piece == "r"
        assert selection.stage == "verifying"
        window._show_promotion_confirmation.assert_not_called()
        window._occupancy_detector.reset_observations.assert_not_called()
    details = window._record_runtime_diagnostic.call_args.kwargs["details"]
    assert details["occupied_choices"] == (("q",) if reselected else ())
    assert set(details["scores"]) == {"q", "r", "b", "n"}


@pytest.mark.parametrize("changed_choice", [True, False])
def test_offline_promotion_checks_quick_reselection_on_fresh_black_frames(
    monkeypatch: pytest.MonkeyPatch,
    changed_choice: bool,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import cv2
    import numpy as np

    from src.chess_camera.camera_app import _PendingPromotionSelection
    from src.chess_camera.promotion_selection import (
        ManipulationSettlingDetector,
        promotion_choice_polygons,
    )

    coords = np.arange(100, 501, 50, dtype=np.float32)
    grid = np.stack(np.meshgrid(coords, coords), axis=-1)
    reference = np.full((600, 600, 3), 120, dtype=np.uint8)
    observed = reference.copy()
    cv2.circle(observed, (375 if changed_choice else 275, 75), 14, (20, 20, 20), -1)
    selection = _PendingPromotionSelection(
        ((1, 2), (0, 1)), "top", promotion_choice_polygons(grid, "top"), reference,
        stage="confirmation", piece="b", quiet_probe_available=True,
    )
    callbacks = []
    timer = SimpleNamespace(singleShot=lambda _delay, callback: callbacks.append(callback))
    monkeypatch.setattr("src.chess_camera.camera_app.QTimer", timer)
    window = SimpleNamespace(
        _pending_promotion_selection=selection,
        _latest_frame=observed,
        _game_mode="offline-game",
        _lichess_game_controller=None,
        _calibration_result=SimpleNamespace(mapping=SimpleNamespace(camera_grid=grid)),
        _physical_board_square=lambda row, column: (row, column),
        _obstruction_blocks=MagicMock(side_effect=[True, False]),
        _occupancy_detector=MagicMock(),
        _check_start_during_promotion_blackout=MagicMock(return_value=False),
        _promotion_activity_detector=ManipulationSettlingDetector(
            arming_observations=1, quiet_observations=2,
        ),
        _projector_window=MagicMock(),
        _alignment_monitor=MagicMock(),
        _projector_status=MagicMock(),
        _occupancy_status=MagicMock(),
        _record_runtime_diagnostic=MagicMock(),
        _show_promotion_confirmation=MagicMock(),
    )
    window._finish_promotion_blackout = lambda generation: (
        CameraWindow._finish_promotion_blackout(window, generation)
    )

    for _ in range(4):
        window._latest_frame = observed.copy()
        CameraWindow._update_promotion_selection(window)
    window._projector_window.show_black.assert_called_once()
    window._obstruction_blocks.assert_not_called()
    assert len(callbacks) == 1
    callbacks[0]()
    window._obstruction_blocks.assert_not_called()

    window._latest_frame = observed.copy()
    CameraWindow._update_promotion_selection(window)
    assert selection.piece == "b"
    window._record_runtime_diagnostic.assert_not_called()
    CameraWindow._update_promotion_selection(window)
    assert window._obstruction_blocks.call_count == 1

    window._latest_frame = observed.copy()
    CameraWindow._update_promotion_selection(window)
    assert selection.piece == ("q" if changed_choice else "b")
    assert selection.quiet_probe_available is changed_choice
    window._show_promotion_confirmation.assert_called_once()


@pytest.mark.parametrize(
    ("mode", "evidence"),
    [
        ("lichess", "confirmed"),
        ("offline-game", "confirmed"),
        ("offline-game", "empty-destination"),
        ("offline-game", "unknown-destination"),
        ("offline-game", "latest-frame-empty"),
        ("offline-game", "wrong-colour"),
        ("offline-game", "occupied-source"),
        ("offline-game", "stabilizing"),
        ("offline-game", "obstructed"),
    ],
)
def test_promotion_replacement_requires_measured_occupancy(
    mode: str, evidence: str,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np

    from src.chess_camera.camera_app import _PendingPromotionSelection
    from src.chess_camera.occupancy import OccupancyResult, OccupancyUpdate

    move = ((1, 1), (0, 2))
    source, destination = move
    selection = _PendingPromotionSelection(
        move,
        "top",
        np.zeros((4, 4, 2), dtype=np.float32),
        np.zeros((20, 20, 3), dtype=np.uint8),
        stage="verifying",
        piece="n",
    )
    result = MagicMock()
    controller = MagicMock()
    controller.physical_position = {
        source: "P",
        destination: "b",
        (7, 4): "K",
    }
    controller.prepare_local_move.return_value = ("b7c8n", result)
    tracker = MagicMock()
    begin_submission = MagicMock()
    accept_offline = MagicMock()
    labels = np.full((8, 8), "empty", dtype="<U8")
    labels[7, 4] = "occupied"
    labels[destination] = "occupied"
    if evidence == "empty-destination":
        labels[destination] = "empty"
    if evidence == "unknown-destination":
        labels[destination] = "unknown"
    if evidence == "occupied-source":
        labels[source] = "occupied"
    scores = np.where(labels == "occupied", 0.95, 0.05).astype(np.float32)
    if evidence == "latest-frame-empty":
        scores[destination] = 0.05
    white = np.full((8, 8), 0.95, dtype=np.float32)
    if evidence == "wrong-colour":
        white[destination] = 0.05
    occupancy = OccupancyResult(labels, scores)
    detector = SimpleNamespace(
        observe=MagicMock(return_value=(
            OccupancyUpdate("stabilizing", 1, 3, None)
            if evidence == "stabilizing" else OccupancyUpdate("stable", 3, 3, occupancy)
        )),
        latest=SimpleNamespace(occupancy=scores, white=white),
        reset_observations=MagicMock(),
        model=SimpleNamespace(
            occupancy_threshold=0.5,
            occupancy_uncertainty=0.1,
            colour_confidence_threshold=0.8,
        ),
    )
    window = SimpleNamespace(
        _pending_promotion_selection=selection,
        _lichess_game_controller=controller if mode == "lichess" else None,
        _game_mode=mode,
        _piece_synchronizer=SimpleNamespace(position=controller.physical_position),
        _physical_board_square=lambda row, column: (row, column),
        _latest_frame=np.zeros((20, 20, 3), dtype=np.uint8),
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(
                camera_grid=np.zeros((9, 9, 2), dtype=np.float32)
            )
        ),
        _reference_move_tracker=tracker,
        _occupancy_detector=detector,
        _occupancy_status=MagicMock(),
        _board_quarter_turns=0,
        _fail_promotion_selection=MagicMock(),
        _begin_lichess_local_move_submission=begin_submission,
        _accept_offline_promotion=accept_offline,
        _show_promotion_confirmation=MagicMock(),
        _obstruction_blocks=lambda **_kwargs: evidence == "obstructed",
    )
    window._detect_automatic_starting_position = lambda update: (
        CameraWindow._detect_automatic_starting_position(window, update)
    )

    CameraWindow._verify_promotion_replacement(window)
    tracker.observe.assert_not_called()

    if evidence != "confirmed":
        tracker.stage_accepted_reference.assert_not_called()
        begin_submission.assert_not_called()
        accept_offline.assert_not_called()
        assert window._pending_promotion_selection is selection
        assert selection.piece == "n"
        if evidence == "obstructed":
            detector.observe.assert_not_called()
            detector.reset_observations.assert_called_once()
            window._show_promotion_confirmation.assert_not_called()
        elif evidence == "stabilizing":
            CameraWindow._verify_promotion_replacement(window)
            detector.observe.assert_called_once()
            window._show_promotion_confirmation.assert_not_called()
        else:
            window._show_promotion_confirmation.assert_called_once_with(
                "Clear b7 and place the selected piece on c8."
            )
        return
    tracker.stage_accepted_reference.assert_called_once_with(
        window._latest_frame,
        window._calibration_result.mapping.camera_grid,
        0,
        move,
    )
    if mode == "offline-game":
        accept_offline.assert_called_once_with(move, "n")
        begin_submission.assert_not_called()
        return
    controller.prepare_local_move.assert_called_once_with(move, "n")
    begin_submission.assert_called_once_with(move, "b7c8n", result)
    assert window._pending_promotion_selection is None


@pytest.mark.parametrize("lichess", [False, True])
def test_promotion_destination_click_confirms_knight_without_measured_occupancy(
    monkeypatch, lichess: bool,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QMessageBox

    from src.chess_camera.camera_app import _PendingPromotionSelection

    fen = "k7/6P1/8/8/8/8/8/K7 w - - 0 1"
    game = LegalGame(fen)
    controller = LichessGameController("game1234", fen, "white", "Opponent") if lichess else None
    if controller is not None:
        controller.accept_server_history(())
    move = ((1, 6), (0, 6))
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    grid = np.zeros((9, 9, 2), dtype=np.float32)
    selection = _PendingPromotionSelection(
        move, "top", np.zeros((4, 4, 2), dtype=np.float32), frame,
        stage="confirmation", piece="n",
    )
    window = MagicMock()
    window._pending_promotion_selection = selection
    window._lichess_game_controller = controller
    window._game_mode = "diagnostic" if lichess else "offline-game"
    window._offline_clock_enabled = False
    window._legal_game = game
    window._latest_frame = frame
    window._calibration_result = SimpleNamespace(mapping=SimpleNamespace(camera_grid=grid))
    window._board_quarter_turns = 0
    window._obstruction_blocks.return_value = True
    window._begin_lichess_local_move_submission.return_value = True
    window._finish_promotion_blackout.side_effect = lambda generation: (
        CameraWindow._finish_promotion_blackout(window, generation)
    )
    question = MagicMock(side_effect=[QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes])
    scheduled = MagicMock()
    monkeypatch.setattr(QMessageBox, "question", question)
    monkeypatch.setattr(QTimer, "singleShot", scheduled)

    CameraWindow._board_square_clicked(window, 0, 5)
    question.assert_not_called()
    CameraWindow._board_square_clicked(window, *move[1])
    assert selection.stage == "confirmation"
    scheduled.assert_not_called()
    CameraWindow._board_square_clicked(window, *move[1])
    assert "g7 to g8, promoting to knight" in question.call_args.args[2]
    assert selection.stage == "manual-blackout"
    scheduled.call_args.args[1]()
    window._reference_move_tracker.stage_accepted_reference.assert_not_called()
    window._latest_frame = frame.copy()
    CameraWindow._update_promotion_selection(window)
    window._reference_move_tracker.stage_accepted_reference.assert_not_called()

    window._latest_frame = frame.copy()
    window._obstruction_blocks.return_value = False
    CameraWindow._update_promotion_selection(window)
    window._reference_move_tracker.stage_accepted_reference.assert_called_once_with(
        window._latest_frame, grid, 0, move,
    )
    window._occupancy_detector.observe.assert_not_called()
    window._reference_move_tracker.observe.assert_not_called()
    if controller is not None:
        submitted_move, uci, result = window._begin_lichess_local_move_submission.call_args.args
        assert submitted_move == move
        assert uci == "g7g8n"
        assert result.position[move[1]] == "N"
        assert controller.server_fen == fen
        assert window._pending_promotion_selection is None
        window._accept_offline_promotion.assert_not_called()
    else:
        window._accept_offline_promotion.assert_called_once_with(move, "n")
        window._begin_lichess_local_move_submission.assert_not_called()


def test_offline_selected_promotion_commits_selected_piece() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.chess_camera.chess_position import PiecePositionSynchronizer

    game = LegalGame("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    synchronizer = PiecePositionSynchronizer()
    synchronizer.restore(game.position)
    window = SimpleNamespace(
        _piece_synchronizer=synchronizer,
        _legal_game=game,
        _reference_move_tracker=MagicMock(),
        _pending_promotion_selection=object(),
        _board_widget=MagicMock(),
        _last_rejected_move=None,
        _persist_piece_position=MagicMock(),
        _persist_move_reference=MagicMock(),
        _persist_game_state=MagicMock(),
        _offline_clock_move_accepted=MagicMock(),
        _update_turn_indicator=MagicMock(),
        _piece_status=MagicMock(),
        _project_offline_accepted_move=MagicMock(),
        _fail_promotion_selection=MagicMock(),
    )

    CameraWindow._accept_offline_promotion(
        window,
        ((1, 0), (0, 0)),
        "n",
    )

    assert game.position[(0, 0)] == "N"
    assert synchronizer.position[(0, 0)] == "N"
    assert window._pending_promotion_selection is None
    window._project_offline_accepted_move.assert_called_once_with(
        ((1, 0), (0, 0))
    )
    window._offline_clock_move_accepted.assert_called_once_with()


def test_promotion_selection_marks_camera_recognition_boundary(monkeypatch) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np

    telemetry = MagicMock()
    window = SimpleNamespace(
        _latest_frame=np.zeros((100, 100, 3), dtype=np.uint8),
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(camera_grid=object())
        ),
        _board_quarter_turns=0,
        _pending_promotion_selection=None,
        _live_gameplay_telemetry=telemetry,
        _show_promotion_choices=MagicMock(),
        _fail_promotion_selection=MagicMock(),
    )
    monkeypatch.setattr(
        "src.chess_camera.camera_app.promotion_choice_polygons",
        lambda *_args: (),
    )
    monkeypatch.setattr(
        "src.chess_camera.camera_app.validate_promotion_polygons",
        lambda *_args: None,
    )

    CameraWindow._start_promotion_selection(
        window,
        ((1, 0), (0, 0)),
    )

    telemetry.start_promotion_selection.assert_called_once()
    window._show_promotion_choices.assert_called_once_with()
    assert window._pending_promotion_selection is not None


def test_offline_mode_mismatch_is_preserved_for_explicit_recovery() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.chess_camera.chess_position import PiecePositionSynchronizer

    saved = LegalGame()
    physical = LegalGame()
    physical.apply_move((6, 4), (4, 4))
    synchronizer = PiecePositionSynchronizer()
    synchronizer.restore(physical.position)
    settings = MagicMock()
    settings.value.side_effect = lambda key, default="": {
        "game/mode": "offline-game",
        "game/offline_fen": saved.fen,
    }.get(key, default)
    window = SimpleNamespace(
        _settings=settings,
        _piece_synchronizer=synchronizer,
        _legal_game=LegalGame(),
        _game_mode="diagnostic",
        _pending_offline_restore_game=None,
        _offline_mode_recovery_error=None,
        _automatic_start_reset_recovery=False,
        _activate_offline_after_reset=False,
    )

    CameraWindow._restore_game_mode(window)

    assert window._pending_offline_restore_game is not None
    assert window._pending_offline_restore_game.fen == saved.fen
    assert window._automatic_start_reset_recovery is True
    assert window._activate_offline_after_reset is True
    assert window._game_mode == "diagnostic"
    settings.setValue.assert_not_called()
    settings.remove.assert_not_called()
    settings.sync.assert_not_called()


@pytest.mark.parametrize("camera_paused", [False, True])
def test_startup_preserves_ui_game_instead_of_automatically_resetting(camera_paused: bool) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.chess_camera.chess_position import PiecePositionSynchronizer

    saved = LegalGame()
    saved.apply_move((6, 4), (4, 4))
    synchronizer = PiecePositionSynchronizer()
    synchronizer.reset()
    settings = MagicMock()
    settings.value.side_effect = lambda key, default="": {
        "game/mode": "offline-game",
        "game/offline_fen": saved.fen,
    }.get(key, default)
    window = SimpleNamespace(
        _settings=settings,
        _piece_synchronizer=synchronizer,
        _legal_game=LegalGame(),
        _game_mode="diagnostic",
        _pending_offline_restore_game=None,
        _offline_mode_recovery_error=None,
        _automatic_start_reset_recovery=False,
        _activate_offline_after_reset=False,
        _offline_camera_paused=camera_paused,
        _board_widget=MagicMock(),
    )

    CameraWindow._restore_game_mode(window)

    if camera_paused:
        assert window._pending_offline_restore_game is None
        assert not window._startup_offline_reference_refresh_pending
        assert not window._activate_offline_after_reset
        assert window._game_mode == "offline-game"
        assert window._legal_game.fen == saved.fen
        window._board_widget.set_pieces.assert_called_once_with(saved.position)
    else:
        assert window._pending_offline_restore_game is not None
        assert window._automatic_start_reset_recovery
        assert window._activate_offline_after_reset
        assert window._game_mode == "diagnostic"


def test_pending_startup_offline_recovery_is_non_modal() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    window = SimpleNamespace(
        _automatic_start_reset_recovery=False,
        _pending_offline_restore_game=LegalGame(),
        _offline_mode_recovery_error=None,
        _piece_status=MagicMock(),
        _record_runtime_diagnostic=MagicMock(),
    )

    CameraWindow._report_pending_startup_offline_recovery(window)

    message = (
        "A saved Offline game requires recovery. Select Offline mode to "
        "choose a recovery action."
    )
    window._piece_status.setText.assert_called_once_with(message)
    window._record_runtime_diagnostic.assert_called_once_with(
        "offline-recovery-pending",
        message,
    )


def test_failed_automatic_startup_reset_does_not_open_dialog() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    window = SimpleNamespace(
        _reset_to_start_requested=True,
        _automatic_start_reset_recovery=True,
        _activate_offline_after_reset=True,
        _offline_mode_recovery_error=None,
        _piece_status=MagicMock(),
        _occupancy_status=MagicMock(),
    )

    with patch(
        "src.chess_camera.camera_app.QTimer.singleShot"
    ) as single_shot:
        CameraWindow._complete_starting_position_reset(
            window,
            frozenset(),
        )

    single_shot.assert_not_called()
    assert window._automatic_start_reset_recovery is False
    assert window._activate_offline_after_reset is False
    assert window._offline_mode_recovery_error is not None
    assert "Select Offline mode" in window._offline_mode_recovery_error


def test_explicit_offline_selection_opens_pending_recovery_dialog() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    selector = MagicMock()
    selector.itemData.return_value = "offline-game"
    synchronizer = MagicMock()
    synchronizer.position = {}
    window = SimpleNamespace(
        _game_mode_selector=selector,
        _piece_synchronizer=synchronizer,
        _legal_game=LegalGame(),
        _game_mode="diagnostic",
        _sync_game_mode_actions=MagicMock(),
        _update_turn_indicator=MagicMock(),
        _pending_offline_restore_game=LegalGame(),
        _offline_mode_recovery_error="Saved Offline recovery is pending.",
        _show_offline_mode_recovery_dialog=MagicMock(),
        _begin_automatic_offline_start_reset=MagicMock(),
    )

    CameraWindow._game_mode_changed(window, 1)

    window._show_offline_mode_recovery_dialog.assert_called_once_with()
    window._begin_automatic_offline_start_reset.assert_not_called()


def test_stable_starting_occupancy_triggers_automatic_reset(monkeypatch) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.chess_camera.chess_position import starting_occupied_squares

    update = SimpleNamespace(
        state="stable",
        result=SimpleNamespace(
            occupied_squares=starting_occupied_squares()
        ),
    )
    window = SimpleNamespace(
        _lichess_game_controller=None,
        _latest_frame=object(),
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(camera_grid=object())
        ),
        _game_mode="diagnostic",
        _legal_game=LegalGame(),
        _piece_synchronizer=SimpleNamespace(position={}),
        _board_quarter_turns=0,
        _piece_side_orientation_needs_detection=False,
        _activate_offline_after_reset=False,
        _automatic_start_reset_recovery=True,
        _occupancy_status=MagicMock(),
        _piece_status=MagicMock(),
        _complete_starting_position_reset=MagicMock(),
    )

    monkeypatch.setattr(CameraWindow, "_resolve_starting_piece_side", MagicMock(return_value=False))
    detected = CameraWindow._detect_automatic_starting_position(
        window,
        update,
    )

    assert detected is True
    assert window._activate_offline_after_reset is True
    assert window._automatic_start_reset_recovery is False
    window._complete_starting_position_reset.assert_called_once_with(
        starting_occupied_squares()
    )
    window._piece_status.setText.assert_called_once_with(
        "Starting position detected automatically; Offline game ready. "
        "White to move."
    )


def test_strong_single_false_empty_starting_square_triggers_reset(monkeypatch) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np

    from src.chess_camera.chess_position import starting_occupied_squares

    occupied = starting_occupied_squares() - {(0, 5)}
    scores = np.zeros((8, 8), dtype=np.float32)
    scores[0:2, :] = 1.0
    scores[6:8, :] = 1.0
    scores[0, 5] = 0.71
    update = SimpleNamespace(
        state="stable",
        result=SimpleNamespace(
            occupied_squares=occupied,
            scores=scores,
        ),
    )
    window = SimpleNamespace(
        _lichess_game_controller=None,
        _latest_frame=object(),
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(camera_grid=object())
        ),
        _game_mode="offline-game",
        _legal_game=LegalGame(),
        _piece_synchronizer=SimpleNamespace(position={}),
        _board_quarter_turns=0,
        _piece_side_orientation_needs_detection=False,
        _occupancy_detector=SimpleNamespace(
            model=SimpleNamespace(occupancy_threshold=0.8002)
        ),
        _activate_offline_after_reset=False,
        _automatic_start_reset_recovery=False,
        _occupancy_status=MagicMock(),
        _piece_status=MagicMock(),
        _complete_starting_position_reset=MagicMock(),
    )

    monkeypatch.setattr(CameraWindow, "_resolve_starting_piece_side", MagicMock(return_value=False))
    detected = CameraWindow._detect_automatic_starting_position(
        window,
        update,
    )

    assert detected is True
    window._complete_starting_position_reset.assert_called_once_with(
        starting_occupied_squares()
    )


def test_dedicated_start_model_uses_its_own_threshold(monkeypatch) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np

    from src.chess_camera.chess_position import starting_occupied_squares

    occupied = starting_occupied_squares() - {(0, 5)}
    scores = np.zeros((8, 8), dtype=np.float32)
    scores[0:2, :] = 1.0
    scores[6:8, :] = 1.0
    scores[0, 5] = 0.65
    update = SimpleNamespace(
        state="stable",
        result=SimpleNamespace(
            occupied_squares=occupied,
            scores=scores,
        ),
    )
    window = SimpleNamespace(
        _lichess_game_controller=None,
        _latest_frame=object(),
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(camera_grid=object())
        ),
        _game_mode="offline-game",
        _legal_game=LegalGame(),
        _piece_synchronizer=SimpleNamespace(position={}),
        _board_quarter_turns=3,
        _piece_side_orientation_needs_detection=False,
        _occupancy_detector=SimpleNamespace(
            model=SimpleNamespace(occupancy_threshold=0.9)
        ),
        _activate_offline_after_reset=False,
        _automatic_start_reset_recovery=False,
        _occupancy_status=MagicMock(),
        _piece_status=MagicMock(),
        _complete_starting_position_reset=MagicMock(),
    )

    monkeypatch.setattr(CameraWindow, "_resolve_starting_piece_side", MagicMock(return_value=False))
    detected = CameraWindow._detect_automatic_starting_position(
        window,
        update,
        model_threshold=0.8,
    )

    assert detected is True
    window._complete_starting_position_reset.assert_called_once_with(
        starting_occupied_squares()
    )


def test_weak_single_empty_starting_square_does_not_trigger_reset() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np

    from src.chess_camera.chess_position import starting_occupied_squares

    occupied = starting_occupied_squares() - {(0, 5)}
    update = SimpleNamespace(
        state="stable",
        result=SimpleNamespace(
            occupied_squares=occupied,
            scores=np.zeros((8, 8), dtype=np.float32),
        ),
    )
    window = SimpleNamespace(
        _lichess_game_controller=None,
        _game_mode="offline-game",
        _legal_game=LegalGame(),
        _piece_synchronizer=SimpleNamespace(position={}),
        _board_quarter_turns=0,
        _occupancy_detector=SimpleNamespace(
            model=SimpleNamespace(occupancy_threshold=0.8002)
        ),
        _complete_starting_position_reset=MagicMock(),
    )

    detected = CameraWindow._detect_automatic_starting_position(
        window,
        update,
    )

    assert detected is False
    window._complete_starting_position_reset.assert_not_called()


@pytest.mark.parametrize("physical_turns, already_at_start", [
    (3, False), (3, True), (1, True), (None, False),
])
def test_automatic_starting_position_verifies_saved_white_side(
    physical_turns: int | None, already_at_start: bool,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np

    from src.chess_camera.chess_position import starting_occupied_squares

    frame = np.full((800, 800, 3), 120, dtype=np.uint8)
    if physical_turns is not None:
        frame[:, :200] = 230 if physical_turns == 1 else 20
        frame[:, -200:] = 20 if physical_turns == 1 else 230
    coordinates = np.linspace(0, 799, 9, dtype=np.float32)
    grid = np.stack(np.meshgrid(coordinates, coordinates), axis=2)
    game = LegalGame()
    if not already_at_start:
        game.apply_move((6, 4), (4, 4))
    occupied = starting_occupied_squares()
    update = SimpleNamespace(
        state="stable",
        result=SimpleNamespace(occupied_squares=occupied),
    )
    window = SimpleNamespace(
        _lichess_game_controller=None,
        _latest_frame=frame,
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(camera_grid=grid)
        ),
        _game_mode="offline-game",
        _legal_game=game,
        _piece_synchronizer=SimpleNamespace(position=game.position),
        _piece_side_orientation_needs_detection=False,
        _board_quarter_turns=1,
        _occupancy_detector=MagicMock(),
        _gameplay_occupancy_refresh_pending=False,
        _settings=MagicMock(),
        _refresh_pending_lichess_guidance=MagicMock(),
        _activate_offline_after_reset=False,
        _automatic_start_reset_recovery=False,
        _occupancy_status=MagicMock(),
        _piece_status=MagicMock(),
        _complete_starting_position_reset=MagicMock(),
    )

    detected = CameraWindow._detect_automatic_starting_position(window, update)
    if physical_turns is None:
        assert detected is True
        assert window._gameplay_occupancy_refresh_pending is True
        assert "side is unresolved" in window._piece_status.setText.call_args.args[0]
        assert window._board_quarter_turns == 1
        window._complete_starting_position_reset.assert_not_called()
        window._settings.setValue.assert_not_called()
        return
    if physical_turns == 1:
        assert detected is False
        window._complete_starting_position_reset.assert_not_called()
        window._settings.setValue.assert_not_called()
        return
    assert detected is True
    assert window._board_quarter_turns == 3
    window._occupancy_detector.reset_observations.assert_called_once_with()
    assert window._piece_side_orientation_needs_detection is False
    window._settings.setValue.assert_called_once()
    window._settings.sync.assert_called_once_with()
    window._complete_starting_position_reset.assert_called_once_with(occupied)


def test_completed_starting_reset_replaces_occupancy_overlay() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.chess_camera.chess_position import (
        PiecePositionSynchronizer,
        starting_occupied_squares,
    )

    occupied = starting_occupied_squares()
    board_widget = MagicMock()
    window = SimpleNamespace(
        _reset_to_start_requested=True,
        _automatic_start_reset_recovery=False,
        _activate_offline_after_reset=False,
        _piece_synchronizer=PiecePositionSynchronizer(),
        _legal_game=LegalGame(),
        _update_turn_indicator=MagicMock(),
        _board_widget=board_widget,
        _persist_piece_position=MagicMock(),
        _persist_game_state=MagicMock(),
        _last_rejected_move=((1, 1), (2, 1)),
        _illegal_correction_last_projected_move=((1, 1), (2, 1)),
        _piece_status=MagicMock(),
        _latest_frame=object(),
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(camera_grid=object())
        ),
        _reference_move_tracker=MagicMock(),
        _board_quarter_turns=0,
        _persist_move_reference=MagicMock(),
        _occupancy_status=MagicMock(),
        _startup_offline_reference_refresh_pending=True,
        _offline_restore_requested=True,
        _reconciliation_requested=True,
        _reconciliation_blackout_pending=True,
        _reconciliation_reference_acceptance_pending=False,
        _reconciliation_blackout_generation=4,
        _reconcile_button=MagicMock(),
    )

    CameraWindow._complete_starting_position_reset(window, occupied)

    board_widget.set_occupied_squares.assert_called_once_with(occupied)
    assert window._illegal_correction_last_projected_move is None
    assert window._startup_offline_reference_refresh_pending is False
    assert window._offline_restore_requested is False
    assert window._reconciliation_requested is False
    assert window._reconciliation_blackout_pending is False
    assert window._reconciliation_blackout_generation == 5
    board_widget.set_reconciliation_squares.assert_called_once_with(())


def test_provisional_starting_occupancy_reports_fast_confirmation() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.chess_camera.chess_position import starting_occupied_squares

    update = SimpleNamespace(
        state="stabilizing",
        observation_count=1,
        required_observations=2,
        result=SimpleNamespace(
            occupied_squares=starting_occupied_squares()
        ),
    )
    window = SimpleNamespace(
        _lichess_game_controller=None,
        _latest_frame=object(),
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(camera_grid=object())
        ),
        _game_mode="diagnostic",
        _legal_game=LegalGame(),
        _piece_synchronizer=SimpleNamespace(position={}),
        _board_quarter_turns=0,
        _occupancy_status=MagicMock(),
        _piece_status=MagicMock(),
        _complete_starting_position_reset=MagicMock(),
    )

    detected = CameraWindow._detect_automatic_starting_position(
        window,
        update,
    )

    assert detected is True
    window._complete_starting_position_reset.assert_not_called()
    window._piece_status.setText.assert_called_once_with(
        "Starting position detected; confirming stability (1/2)."
    )


def test_temporary_diagnostic_mode_restarts_in_matching_offline_game() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.chess_camera.chess_position import PiecePositionSynchronizer

    saved = LegalGame()
    saved.apply_move((6, 4), (4, 4))
    synchronizer = PiecePositionSynchronizer()
    synchronizer.restore(saved.position)
    settings = MagicMock()
    settings.value.side_effect = lambda key, default="": {
        "game/mode": "diagnostic",
        "game/offline_fen": saved.fen,
    }.get(key, default)
    window = SimpleNamespace(
        _settings=settings,
        _piece_synchronizer=synchronizer,
        _legal_game=LegalGame(),
        _game_mode="diagnostic",
        _pending_offline_restore_game=None,
        _offline_mode_recovery_error=None,
        _automatic_start_reset_recovery=False,
        _activate_offline_after_reset=False,
    )

    CameraWindow._restore_game_mode(window)

    assert window._game_mode == "offline-game"
    assert window._legal_game.fen == saved.fen
    assert window._pending_offline_restore_game is None
    assert window._startup_offline_reference_refresh_pending is True
    settings.setValue.assert_not_called()


def test_pending_turn_inference_is_restored_with_matching_position() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.chess_camera.chess_position import PiecePositionSynchronizer

    position = LegalGame().position
    position.pop((6, 0))
    game = _inferred_offline_game_for_source(position, (1, 0))
    assert game is not None
    synchronizer = PiecePositionSynchronizer()
    synchronizer.restore(position)
    settings = MagicMock()
    settings.value.side_effect = lambda key, default="": {
        "game/mode": "offline-game",
        "game/offline_fen": game.fen,
        "game/offline_turn_inference_pending": True,
    }.get(key, default)
    window = SimpleNamespace(
        _settings=settings,
        _piece_synchronizer=synchronizer,
        _legal_game=LegalGame(),
        _game_mode="diagnostic",
        _offline_turn_inference_pending=False,
        _pending_offline_games=None,
        _pending_offline_restore_game=None,
        _offline_mode_recovery_error=None,
        _automatic_start_reset_recovery=False,
        _activate_offline_after_reset=False,
    )

    CameraWindow._restore_game_mode(window)

    assert window._game_mode == "offline-game"
    assert window._offline_turn_inference_pending is True
    assert window._pending_offline_games is not None
    assert window._startup_offline_reference_refresh_pending is True


def test_restored_offline_game_skips_disabled_reconciliation() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    window = SimpleNamespace(
        _startup_offline_reference_refresh_pending=True,
        _begin_physical_reconciliation=MagicMock(),
        _queue_clean_reconciliation_reference_capture=MagicMock(),
        _cancel_disabled_reconciliation=MagicMock(),
    )

    CameraWindow._start_pending_offline_reference_refresh(window)

    assert window._startup_offline_reference_refresh_pending is False
    window._begin_physical_reconciliation.assert_not_called()
    window._queue_clean_reconciliation_reference_capture.assert_not_called()
    window._cancel_disabled_reconciliation.assert_called_once_with()


def test_startup_checks_wait_for_live_camera_grid_verification() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    window = SimpleNamespace(
        _latest_frame=object(),
        _calibration_result=object(),
        _calibrator=SimpleNamespace(active=False),
        _camera_geometry_ready=False,
        _occupancy_status=MagicMock(),
        _startup_offline_reference_refresh_pending=True,
        _start_pending_offline_reference_refresh=MagicMock(),
    )

    CameraWindow._update_occupancy(window)

    window._start_pending_offline_reference_refresh.assert_not_called()
    window._occupancy_status.setText.assert_called_once_with(
        "Occupancy waiting for live camera-grid verification."
    )


def test_reference_first_gameplay_skips_full_occupancy_while_watching() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    tracker = SimpleNamespace(
        initialized=True,
        last_state="watching",
        observation_count=4,
    )

    def observe_reference() -> None:
        tracker.observation_count += 1
        tracker.last_state = "watching"

    window = SimpleNamespace(
        _reset_to_start_requested=False,
        _reconciliation_requested=False,
        _offline_restore_requested=False,
        _piece_synchronizer=SimpleNamespace(initialized=True),
        _reference_move_tracker=tracker,
        _gameplay_occupancy_refresh_pending=False,
        _gameplay_confirmation_occupied_ui=None,
        _automatic_start_probe_ready_at=float("inf"),
        _game_mode="offline-game",
        _lichess_game_controller=None,
        _legal_game=LegalGame(),
        _update_reference_move_tracking=MagicMock(
            side_effect=observe_reference
        ),
        _occupancy_detector=SimpleNamespace(
            reset_observations=MagicMock()
        ),
    )

    handled = CameraWindow._run_reference_first_gameplay_tick(window)

    assert handled
    window._update_reference_move_tracking.assert_called_once_with()
    window._occupancy_detector.reset_observations.assert_not_called()


@pytest.mark.parametrize(
    "state",
    [
        "accepted",
        "pending-capture",
        "pending-castling",
        "pending-en-passant",
        "ambiguous",
        "waiting-for-clear",
    ],
)
def test_reference_first_gameplay_requests_occupancy_for_key_states(
    state: str,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    tracker = SimpleNamespace(
        initialized=True,
        last_state="watching",
        observation_count=4,
    )

    def observe_reference() -> None:
        tracker.observation_count += 1
        tracker.last_state = state

    window = SimpleNamespace(
        _reset_to_start_requested=False,
        _reconciliation_requested=False,
        _offline_restore_requested=False,
        _piece_synchronizer=SimpleNamespace(initialized=True),
        _reference_move_tracker=tracker,
        _gameplay_occupancy_refresh_pending=False,
        _gameplay_confirmation_occupied_ui=None,
        _automatic_start_probe_ready_at=float("inf"),
        _game_mode="offline-game",
        _lichess_game_controller=None,
        _legal_game=LegalGame(),
        _update_reference_move_tracking=MagicMock(
            side_effect=observe_reference
        ),
        _occupancy_detector=SimpleNamespace(
            reset_observations=MagicMock()
        ),
    )

    handled = CameraWindow._run_reference_first_gameplay_tick(window)

    assert handled
    assert window._gameplay_occupancy_refresh_pending
    window._occupancy_detector.reset_observations.assert_called_once_with()


def test_reference_first_gameplay_retries_unchanged_ambiguity() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    tracker = SimpleNamespace(
        initialized=True,
        last_state="ambiguous",
        observation_count=4,
    )

    def observe_reference() -> None:
        tracker.observation_count += 1

    window = SimpleNamespace(
        _reset_to_start_requested=False,
        _reconciliation_requested=False,
        _offline_restore_requested=False,
        _piece_synchronizer=SimpleNamespace(initialized=True),
        _reference_move_tracker=tracker,
        _gameplay_occupancy_refresh_pending=False,
        _gameplay_confirmation_occupied_ui=None,
        _automatic_start_probe_ready_at=float("inf"),
        _game_mode="offline-game",
        _lichess_game_controller=None,
        _legal_game=LegalGame(),
        _update_reference_move_tracking=MagicMock(
            side_effect=observe_reference
        ),
        _occupancy_detector=SimpleNamespace(
            reset_observations=MagicMock()
        ),
    )

    handled = CameraWindow._run_reference_first_gameplay_tick(window)

    assert handled
    assert window._gameplay_occupancy_refresh_pending
    window._occupancy_detector.reset_observations.assert_called_once_with()


def test_reference_first_gameplay_retains_occupancy_through_confirmation() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock, call

    occupied = frozenset({(4, 1)})
    tracker = SimpleNamespace(
        initialized=True,
        last_state="settling",
        observation_count=4,
    )
    states = iter(("candidate", "accepted"))

    def observe_reference(_occupied) -> None:
        tracker.observation_count += 1
        tracker.last_state = next(states)

    window = SimpleNamespace(
        _reset_to_start_requested=False,
        _reconciliation_requested=False,
        _offline_restore_requested=False,
        _piece_synchronizer=SimpleNamespace(initialized=True),
        _reference_move_tracker=tracker,
        _gameplay_occupancy_refresh_pending=False,
        _gameplay_confirmation_occupied_ui=occupied,
        _automatic_start_probe_ready_at=float("inf"),
        _game_mode="offline-game",
        _lichess_game_controller=None,
        _legal_game=LegalGame(),
        _update_reference_move_tracking=MagicMock(
            side_effect=observe_reference
        ),
        _occupancy_detector=SimpleNamespace(
            reset_observations=MagicMock()
        ),
    )

    assert CameraWindow._run_reference_first_gameplay_tick(window)
    assert window._gameplay_confirmation_occupied_ui == occupied
    assert not window._gameplay_occupancy_refresh_pending

    assert CameraWindow._run_reference_first_gameplay_tick(window)
    assert window._gameplay_confirmation_occupied_ui is None
    assert window._gameplay_occupancy_refresh_pending
    assert window._update_reference_move_tracking.call_args_list == [
        call(occupied),
        call(occupied),
    ]


@pytest.mark.parametrize("already_at_start", [False, True])
@pytest.mark.parametrize("clock_expired", [False, True])
def test_reference_first_gameplay_probes_automatic_start_every_five_seconds(
    already_at_start: bool,
    clock_expired: bool,
    monkeypatch,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import src.chess_camera.camera_app as camera_app

    game = LegalGame()
    if not already_at_start:
        game.apply_move((6, 4), (4, 4))
    tracker = SimpleNamespace(
        initialized=True,
        last_state="watching",
        observation_count=4,
    )

    def observe_reference() -> None:
        tracker.observation_count += 1

    window = SimpleNamespace(
        _latest_frame=object(),
        _calibration_result=object(),
        _pending_lichess_local_move=None,
        _offline_clock_enabled=clock_expired,
        _offline_clock=SimpleNamespace(
            snapshot=lambda: SimpleNamespace(expired_player="white"),
        ),
        _reset_to_start_requested=False,
        _reconciliation_requested=False,
        _offline_restore_requested=False,
        _piece_synchronizer=SimpleNamespace(
            initialized=True,
            position=game.position,
        ),
        _reference_move_tracker=tracker,
        _gameplay_occupancy_refresh_pending=False,
        _gameplay_confirmation_occupied_ui=None,
        _automatic_start_probe_ready_at=5.0,
        _game_mode="offline-game",
        _lichess_game_controller=None,
        _legal_game=game,
        _update_reference_move_tracking=MagicMock(
            side_effect=observe_reference
        ),
        _occupancy_detector=SimpleNamespace(
            reset_observations=MagicMock()
        ),
    )
    if clock_expired:
        window._update_reference_move_tracking = (
            lambda: CameraWindow._update_reference_move_tracking(window)
        )
    now = iter((0.0, 4.999, 5.0))
    monkeypatch.setattr(camera_app, "monotonic", lambda: next(now))

    assert CameraWindow._run_reference_first_gameplay_tick(window)
    assert not window._gameplay_occupancy_refresh_pending
    window._occupancy_detector.reset_observations.assert_not_called()

    assert CameraWindow._run_reference_first_gameplay_tick(window)
    assert not window._gameplay_occupancy_refresh_pending
    window._occupancy_detector.reset_observations.assert_not_called()

    assert CameraWindow._run_reference_first_gameplay_tick(window)
    assert window._gameplay_occupancy_refresh_pending
    assert window._automatic_start_probe_ready_at == 10.0
    window._occupancy_detector.reset_observations.assert_called_once_with()
    if clock_expired:
        assert tracker.observation_count == 4


@pytest.mark.parametrize("turns", range(4))
def test_stable_gameplay_occupancy_updates_reference_tracker(turns: int) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np
    from src.chess_camera.occupancy import OccupancyResult, OccupancyUpdate

    frame = np.full((300, 300, 3), 80, np.uint8)
    grid = np.zeros((9, 9, 2), np.float32)
    labels = np.full((8, 8), "empty", dtype="<U8")
    labels[2, 0] = "occupied"
    scores = np.full((8, 8), 0.1, np.float32)
    scores[2, 0] = 0.9
    result = OccupancyResult(labels, scores, {(2, 0): "white"})
    detector = SimpleNamespace(
        model=SimpleNamespace(
            occupancy_threshold=0.5,
            model_digest="gameplay-model",
        ),
        observe=MagicMock(return_value=OccupancyUpdate("stable", 3, 3, result)),
    )
    window = SimpleNamespace(
        _latest_frame=frame,
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(camera_grid=grid)
        ),
        _calibrator=SimpleNamespace(active=False),
        _camera_geometry_ready=True,
        _vision_tools=SimpleNamespace(),
        _occupancy_status=MagicMock(),
        _lichess_guidance_projection_active=False,
        _illegal_correction_projection_active=False,
        _startup_offline_reference_refresh_pending=False,
        _activate_offline_after_reset=False,
        _pending_promotion_selection=None,
        _illegal_correction_blackout_pending=False,
        _offline_move_marking_active=False,
        _offline_move_marking_blackout_pending=False,
        _lichess_guidance_blackout_pending=False,
        _reconciliation_blackout_pending=False,
        _alignment_monitor=SimpleNamespace(output_mode="black"),
        _detect_current_board_orientation=MagicMock(),
        _board_orientation_needs_detection=False,
        _detect_automatic_starting_position=MagicMock(return_value=False),
        _obstruction_blocks=MagicMock(return_value=False),
        _run_reference_first_gameplay_tick=MagicMock(return_value=False),
        _occupancy_detector=detector,
        _board_quarter_turns=turns,
        _board_illumination_percent=20,
        _piece_side_orientation_needs_detection=False,
        _board_widget=MagicMock(),
        _latest_stable_occupied_ui=None,
        _gameplay_occupancy_refresh_pending=True,
        _gameplay_confirmation_occupied_ui=None,
        _automatic_start_probe_ready_at=0.0,
        _lichess_game_controller=None,
        _game_mode="offline-game",
        _reset_to_start_requested=False,
        _reconciliation_requested=False,
        _offline_restore_requested=False,
        _piece_synchronizer=SimpleNamespace(initialized=True),
        _reference_move_tracker=SimpleNamespace(
            initialized=True,
            suspend_for_obstruction=MagicMock(),
        ),
        _ensure_offline_move_reference=MagicMock(return_value=False),
        _update_reference_move_tracking=MagicMock(),
        _complete_starting_position_reset=MagicMock(),
    )

    CameraWindow._update_occupancy(window)

    assert not window._gameplay_occupancy_refresh_pending
    detector.observe.assert_called_once_with(frame, grid, turns)
    window._board_widget.set_occupied_squares.assert_called_once_with(
        frozenset({(2, 0)}), observed_colours={(2, 0): "white"},
    )
    assert window._gameplay_confirmation_occupied_ui == frozenset({(2, 0)})
    window._update_reference_move_tracking.assert_called_once_with(
        frozenset({(2, 0)})
    )
    assert window._automatic_start_probe_ready_at > 0.0

    detector.reset_observations = MagicMock()
    window._reset_to_start_requested = False
    window._obstruction_blocks.return_value = True
    CameraWindow._update_occupancy(window)
    detector.reset_observations.assert_called_once_with()
    window._reference_move_tracker.suspend_for_obstruction.assert_called_once_with()


@pytest.mark.parametrize(
    "complete_setup", [True, False],
)
def test_illegal_correction_blackout_checks_for_starting_setup(
    monkeypatch, complete_setup: bool,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np

    from src.chess_camera.chess_position import starting_occupied_squares
    from src.chess_camera.occupancy import OccupancyResult, OccupancyUpdate

    game = LegalGame()
    game.apply_move((6, 3), (4, 3))  # d2-d4; returning it was rejected.
    starting = starting_occupied_squares()
    occupied = starting if complete_setup else starting - {(0, 0), (0, 1)}
    labels = np.full((8, 8), "empty", dtype="<U8")
    scores = np.zeros((8, 8), dtype=np.float32)
    for square in occupied:
        labels[square] = "occupied"
        scores[square] = 1.0
    result = OccupancyResult(labels, scores)
    detector = MagicMock()
    detector.observe.side_effect = [
        OccupancyUpdate("stabilizing", 1, 3, None),
        OccupancyUpdate("stabilizing", 2, 3, None),
        OccupancyUpdate("stable", 3, 3, result),
    ]
    window = SimpleNamespace(
        _latest_frame=object(),
        _calibration_result=SimpleNamespace(mapping=SimpleNamespace(camera_grid=object())),
        _calibrator=SimpleNamespace(active=False),
        _camera_geometry_ready=True,
        _lichess_guidance_projection_active=False,
        _illegal_correction_projection_active=False,
        _illegal_correction_generation=1,
        _illegal_correction_blackout_pending=True,
        _startup_offline_reference_refresh_pending=False,
        _activate_offline_after_reset=False,
        _pending_promotion_selection=None,
        _offline_move_marking_active=False,
        _offline_move_marking_blackout_pending=False,
        _lichess_guidance_blackout_pending=False,
        _reconciliation_blackout_pending=False,
        _alignment_monitor=SimpleNamespace(output_mode="black"),
        _detect_current_board_orientation=MagicMock(),
        _board_orientation_needs_detection=False,
        _board_quarter_turns=0,
        _piece_side_orientation_needs_detection=False,
        _obstruction_blocks=MagicMock(return_value=False),
        _occupancy_detector=detector,
        _gameplay_occupancy_refresh_pending=False,
        _gameplay_confirmation_occupied_ui=None,
        _lichess_game_controller=None,
        _game_mode="offline-game",
        _legal_game=game,
        _last_rejected_move=((4, 3), (6, 3)),
        _piece_synchronizer=SimpleNamespace(initialized=True, position=game.position),
        _reference_move_tracker=MagicMock(initialized=True, observation_count=0),
        _reset_to_start_requested=False,
        _reconciliation_requested=False,
        _offline_restore_requested=False,
        _latest_stable_occupied_ui=None,
        _board_widget=MagicMock(),
        _projector_status=MagicMock(),
        _occupancy_status=MagicMock(),
        _piece_status=MagicMock(),
        _record_runtime_diagnostic=MagicMock(),
        _update_reference_move_tracking=MagicMock(),
        _ensure_offline_move_reference=MagicMock(return_value=False),
        _complete_starting_position_reset=MagicMock(),
    )
    window._run_reference_first_gameplay_tick = lambda: (
        CameraWindow._run_reference_first_gameplay_tick(window)
    )
    window._detect_automatic_starting_position = lambda update: (
        CameraWindow._detect_automatic_starting_position(window, update)
    )
    verify_side = MagicMock(return_value=False)
    monkeypatch.setattr(CameraWindow, "_resolve_starting_piece_side", verify_side)

    CameraWindow._update_occupancy(window)
    detector.observe.assert_not_called()
    CameraWindow._finish_illegal_correction_blackout(window, 1)

    for _ in range(2):
        window._latest_frame = object()
        CameraWindow._update_occupancy(window)
    window._update_reference_move_tracking.assert_not_called()
    window._complete_starting_position_reset.assert_not_called()
    verify_side.assert_not_called()
    window._latest_frame = object()
    CameraWindow._update_occupancy(window)
    detector.reset_observations.assert_called_once_with()
    assert detector.observe.call_count == 3

    if complete_setup:
        verify_side.assert_called_once_with(window, starting)
        window._complete_starting_position_reset.assert_called_once_with(starting)
        window._update_reference_move_tracking.assert_not_called()
    else:
        window._update_reference_move_tracking.assert_called_once_with(occupied)
        verify_side.assert_not_called()
        window._complete_starting_position_reset.assert_not_called()


@pytest.mark.parametrize("lichess_at_start", [True, False])
def test_starting_position_takes_precedence_over_lichess(
    monkeypatch, lichess_at_start: bool,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.chess_camera.chess_position import starting_occupied_squares

    game = LegalGame()
    if not lichess_at_start:
        game.apply_move((6, 4), (4, 4))
    controller = SimpleNamespace(
        server_fen=game.fen,
        server_moves=() if lichess_at_start else ("e2e4",),
        physical_position=game.position,
    )
    worker = MagicMock()
    window = SimpleNamespace(
        _game_mode="diagnostic",
        _lichess_game_controller=controller,
        _lichess_worker=worker,
        _lichess_disconnect_requested=False,
        _latest_lichess_game=object(),
        _latest_lichess_state=object(),
        _lichess_connection_button=MagicMock(),
        _lichess_status=MagicMock(),
        _lichess_sync_status=MagicMock(),
        _board_widget=MagicMock(),
        _piece_status=MagicMock(),
        _piece_side_orientation_needs_detection=False,
        _clear_pending_lichess_local_move=MagicMock(),
        _cancel_lichess_guidance_activity=MagicMock(),
        _clear_lichess_game_information=MagicMock(),
        _refresh_lichess_layout=MagicMock(),
        _complete_starting_position_reset=MagicMock(),
    )
    window._toggle_lichess_connection = lambda: CameraWindow._toggle_lichess_connection(window)
    window._disconnect_lichess_for_starting_position = (
        lambda: CameraWindow._disconnect_lichess_for_starting_position(window)
    )
    monkeypatch.setattr(CameraWindow, "_resolve_starting_piece_side", lambda *_: False)
    starting = starting_occupied_squares()
    result = SimpleNamespace(occupied_squares=starting)

    CameraWindow._detect_automatic_starting_position(
        window, SimpleNamespace(state="stabilizing", result=result,
                                observation_count=1, required_observations=3),
    )
    worker.request_stop.assert_not_called()
    window._complete_starting_position_reset.assert_not_called()

    handled = CameraWindow._detect_automatic_starting_position(
        window, SimpleNamespace(state="stable", result=result),
    )
    if lichess_at_start:
        assert not handled
        assert window._lichess_game_controller is controller
        assert not worker.mock_calls
        window._complete_starting_position_reset.assert_not_called()
    else:
        assert handled
        assert window._lichess_game_controller is None
        assert window._latest_lichess_state is None
        assert window._lichess_disconnect_requested
        worker.request_stop.assert_called_once_with()
        assert len(worker.mock_calls) == 1
        window._complete_starting_position_reset.assert_called_once_with(starting)


def test_live_camera_grid_check_does_not_verify_saved_projector() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock, call

    window = SimpleNamespace(
        _camera_geometry_ready=False,
        _projector_validation_live=False,
        _projector_alignment_verified=False,
        _calibration_result=SimpleNamespace(validation=object()),
        _latest_frame=None,
        _set_calibration_indicator=MagicMock(),
        _camera_calibration_indicator=object(),
        _projector_calibration_indicator=object(),
        _projector_window=MagicMock(),
        _projector_status=MagicMock(),
        _reset_occupancy=MagicMock(),
    )

    CameraWindow._camera_grid_checked(window)

    assert window._camera_geometry_ready is True
    window._projector_window.set_calibration_overlays_suppressed.assert_called_once_with(
        False
    )
    window._reset_occupancy.assert_called_once()
    window._set_calibration_indicator.assert_has_calls(
        [
            call(
                window._camera_calibration_indicator,
                "Camera calibration",
                "ok",
                "The current live camera grid was verified.",
            ),
            call(
                window._projector_calibration_indicator,
                "Projector calibration",
                "unverified",
                "Saved projector validation is not a live check. "
                "Waiting for automatic optical verification.",
            ),
        ]
    )


def test_non_starting_occupancy_does_not_attempt_white_side_detection() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    from src.chess_camera.chess_position import starting_occupied_squares

    occupied = set(starting_occupied_squares())
    occupied.discard((6, 4))
    occupied.add((4, 4))
    update = SimpleNamespace(
        state="stable",
        result=SimpleNamespace(occupied_squares=frozenset(occupied)),
    )
    window = SimpleNamespace(
        _lichess_game_controller=None,
        _latest_frame=object(),
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(camera_grid=object())
        ),
        _game_mode="diagnostic",
        _legal_game=LegalGame(),
        _piece_synchronizer=SimpleNamespace(position={}),
        _piece_side_orientation_needs_detection=True,
        _board_quarter_turns=1,
        _piece_status=MagicMock(),
        _complete_starting_position_reset=MagicMock(),
    )

    with patch(
        "src.chess_camera.camera_app.detect_starting_position_orientation",
    ) as detect_side:
        detected = CameraWindow._detect_automatic_starting_position(
            window,
            update,
        )

    assert detected is False
    detect_side.assert_not_called()
    window._piece_status.setText.assert_not_called()
    window._complete_starting_position_reset.assert_not_called()


def test_lichess_authority_cancels_stale_offline_recovery() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    window = SimpleNamespace(
        _reset_to_start_requested=True,
        _activate_offline_after_reset=True,
        _automatic_start_reset_recovery=True,
        _offline_restore_requested=True,
        _pending_offline_restore_game=LegalGame(),
        _offline_mode_recovery_error="saved position mismatch",
        _occupancy_detector=MagicMock(),
        _reference_move_tracker=MagicMock(),
        _record_runtime_diagnostic=MagicMock(),
    )

    CameraWindow._cancel_offline_recovery_for_lichess(window)

    assert window._reset_to_start_requested is False
    assert window._activate_offline_after_reset is False
    assert window._automatic_start_reset_recovery is False
    assert window._offline_restore_requested is False
    assert window._pending_offline_restore_game is None
    assert window._offline_mode_recovery_error is None
    window._occupancy_detector.reset.assert_called_once_with()
    window._reference_move_tracker.reset_activity.assert_called_once_with()
    assert (
        window._record_runtime_diagnostic.call_args.args[0]
        == "lichess-offline-recovery-cancelled"
    )


def test_board_setup_choice_does_not_persist_temporary_mode() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    settings = MagicMock()
    selector = MagicMock()
    window = SimpleNamespace(
        _pending_offline_restore_game=LegalGame(),
        _offline_mode_recovery_error="mismatch",
        _offline_restore_requested=True,
        _activate_offline_after_reset=True,
        _game_mode="offline-game",
        _game_mode_selector=selector,
        _sync_game_mode_actions=MagicMock(),
        _board_widget=MagicMock(),
        _last_rejected_move=((6, 4), (4, 4)),
        _settings=settings,
        _update_turn_indicator=MagicMock(),
        _refresh_offline_clock_display=MagicMock(),
        _projector_window=MagicMock(),
        _board_quarter_turns=0,
        _piece_status=MagicMock(),
    )

    CameraWindow._activate_board_setup_mode(window)

    assert window._game_mode == "diagnostic"
    settings.setValue.assert_not_called()
    settings.remove.assert_not_called()
    settings.sync.assert_not_called()
    assert window._pending_offline_restore_game is None
    window._projector_window.set_edge_clocks.assert_called_once_with(
        None,
        None,
        board_quarter_turns=0,
    )
    window._refresh_offline_clock_display.assert_called_once_with()


def test_generated_collection_disconnects_and_pauses_play_before_opening() -> None:
    from unittest.mock import MagicMock

    window = MagicMock(
        _calibrator=MagicMock(active=True),
        _game_mode="offline-game",
        _lichess_disconnect_requested=False,
        _lichess_submission_thread=None,
        _lichess_game_action_thread=None,
        _lichess_ai_creation_thread=None,
        _pending_promotion_selection=None,
        _reconciliation_requested=False,
        _reconciliation_blackout_pending=False,
    )
    saved_fen = window._legal_game.fen
    window._toggle_lichess_connection.side_effect = (
        lambda: CameraWindow._toggle_lichess_connection(window)
    )
    window._activate_board_setup_mode.side_effect = (
        lambda: CameraWindow._activate_board_setup_mode(window)
    )
    window._occupancy_status.text.return_value = (
        "Gameplay detection paused during generated-position collection."
    )

    def collect() -> None:
        assert window._game_mode == "diagnostic"
        assert window._exclusive_board_diagnostic_active
        assert window._lichess_disconnect_requested
        assert window._lichess_game_controller is None
        window._cancel_projector_calibration.assert_called_once_with()
        window._offline_clock.pause.assert_called_once_with()
        window._lichess_worker.request_stop.assert_called_once_with()
        CameraWindow._timed_occupancy_tick(window)
        CameraWindow._lichess_ongoing_games_received(window, ())

    window._vision_tools.collect_generated_positions.side_effect = collect
    CameraWindow._run_generated_position_collection(window)

    window._vision_tools.collect_generated_positions.assert_called_once_with()
    window._update_occupancy.assert_not_called()
    window._show_lichess_connected.assert_not_called()
    assert window._lichess_client.mock_calls == []
    assert not window._exclusive_board_diagnostic_active
    assert window._game_mode == "diagnostic"
    assert window._legal_game.fen == saved_fen
    window._occupancy_status.setText.assert_called_with(
        "Diagnostic closed; waiting for physical board detection."
    )


@pytest.mark.parametrize("crossing", [False, True])
def test_obstruction_hand_requires_positive_detection(crossing: bool) -> None:
    from unittest.mock import MagicMock

    window = MagicMock()
    window._obstruction_model_path = window._obstruction_model_selection = ""
    window._game_mode = "diagnostic"
    window._lichess_game_controller = None
    window._alignment_monitor.output_mode = "black"
    window._calibrator.active = False
    window._exclusive_board_diagnostic_active = False
    window._obstruction_indicator_active = not crossing
    window._obstruction_baseline_deadline = None
    window._obstruction_blocking = True
    window._obstruction_detected = True
    window._obstruction_crossing_started = None
    window._obstruction_crossing_reported = False
    window._vision_tools.observe_gameplay_obstruction.return_value = True
    window._vision_tools.gameplay_obstruction.detector.crossing_detected = crossing

    CameraWindow._sample_obstruction(window)
    assert CameraWindow._obstruction_blocks(window)
    assert window._obstruction_blocking is True
    CameraWindow._update_obstruction_indicator(window)
    window._projector_window.set_edge_activity_indicator.assert_called_once_with(
        crossing
    )


def test_board_setup_obstruction_uses_edge_observations_without_ai(monkeypatch) -> None:
    from unittest.mock import MagicMock

    window = MagicMock()
    window._obstruction_model_path = window._obstruction_model_selection = ""
    window._game_mode = "diagnostic"
    window._lichess_game_controller = None
    window._alignment_monitor.output_mode = "black"
    window._calibrator.active = False
    window._exclusive_board_diagnostic_active = False
    window._obstruction_baseline_deadline = None
    window._obstruction_crossing_started = None
    window._obstruction_crossing_reported = False
    observation = window._vision_tools.observe_gameplay_obstruction
    observation.side_effect = [True, True, True, True, False]
    detector = window._vision_tools.gameplay_obstruction.detector
    detector.largest_component_bounds = (10, 20, 30, 40)
    clock = iter((0.0, 4.0))
    monkeypatch.setattr("src.chess_camera.camera_app.perf_counter", lambda: next(clock))
    window._obstruction_detector.observe.side_effect = ValueError("No gameplay model installed.")

    for crossing, blocking in (
        (False, True), (True, True), (True, True), (False, True), (False, False),
    ):
        detector.crossing_detected = crossing
        window._latest_frame = object()
        CameraWindow._sample_obstruction(window)
        CameraWindow._sample_obstruction(window)
        assert CameraWindow._obstruction_blocks(window) is blocking
        assert window._obstruction_detected is crossing
    window._reference_move_tracker.reset_activity.assert_not_called()
    window._occupancy_detector.reset_observations.assert_not_called()
    assert window._record_runtime_diagnostic.call_args.args[0] == "gameplay-obstruction-sustained"
    assert window._record_runtime_diagnostic.call_args.kwargs["details"]["bounds"] == (
        10, 20, 30, 40,
    )
    window._obstruction_detector.observe.assert_not_called()
    window._alignment_monitor.output_mode = "paused"
    CameraWindow._sample_obstruction(window)
    assert CameraWindow._obstruction_blocks(window)
    assert not window._obstruction_detected
    window._alignment_monitor.output_mode = "black"
    CameraWindow._sample_obstruction(window)
    assert CameraWindow._obstruction_blocks(window)
    assert observation.call_count == 5


@pytest.mark.parametrize(
    ("mode", "lichess"), [("offline-game", False), ("diagnostic", True), ("diagnostic", False)],
)
def test_selected_obstruction_ai_controls_gate_without_edge_veto(monkeypatch, mode, lichess) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.chess_camera.obstruction_ai import ObstructionClearGate, ObstructionResult

    now = 0.0
    monkeypatch.setattr("src.chess_camera.camera_app.monotonic", lambda: now)
    window = MagicMock()
    window._game_mode = mode
    window._lichess_game_controller = object() if lichess else None
    window._alignment_monitor.output_mode = "black"
    window._calibrator.active = False
    window._exclusive_board_diagnostic_active = False
    window._board_orientation_needs_detection = False
    window._calibration_result = SimpleNamespace(mapping=SimpleNamespace(camera_grid=object()))
    window._obstruction_baseline_deadline = None
    window._obstruction_model_path = "trial.onnx"
    window._obstruction_frame = None
    window._obstruction_ai_observed_at = None
    window._obstruction_ai_gate = ObstructionClearGate()
    window._vision_tools.observe_gameplay_obstruction.return_value = True
    detector = window._obstruction_ai
    detector.model.model_digest = "obstruction-model"

    def observe(decision, delay=0.1):
        nonlocal now
        now += delay
        window._latest_frame = object()
        detector.observe.return_value = ObstructionResult(decision, 0.5)
        CameraWindow._sample_obstruction(window)
        CameraWindow._sample_obstruction(window)
        return CameraWindow._obstruction_blocks(window)

    assert observe("clear")
    assert observe("clear")
    assert observe("clear")
    assert not observe("clear")
    assert detector.observe.call_count == 4
    assert observe("obstructed")
    assert window._obstruction_detected
    assert observe("unknown")
    assert not window._obstruction_detected
    assert observe("clear")
    assert observe("clear")
    assert observe("clear", delay=0.6)
    assert observe("clear")
    assert observe("clear")
    assert not observe("clear")
    detector.observe.side_effect = ValueError("model failed")
    assert observe("clear")
    window._projector_status.setText.assert_called_with("Physical recognition paused: model failed")
    window._vision_tools.observe_gameplay_obstruction.assert_not_called()
    assert window._vision_tools.observe_gameplay_ai_obstruction.called
    assert (
        window._vision_tools.observe_gameplay_ai_obstruction.call_args.kwargs[
            "model_digest"
        ]
        == "obstruction-model"
    )


@pytest.mark.parametrize("timeout", [False, True])
def test_obstruction_baseline_reset_requires_fresh_stable_frames(
    monkeypatch: pytest.MonkeyPatch, timeout: bool,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    now = 0.0
    monkeypatch.setattr("src.chess_camera.camera_app.monotonic", lambda: now)
    window = MagicMock()
    window._obstruction_model_path = window._obstruction_model_selection = ""
    window._calibrator.active = False
    window._exclusive_board_diagnostic_active = False
    window._alignment_monitor.output_mode = "black"
    window._obstruction_detected = True
    window._vision_tools.observe_gameplay_obstruction.return_value = False
    gate = window._vision_tools.gameplay_obstruction
    gate.detector.crossing_detected = False
    settling = window._obstruction_baseline_settling
    settling.observe.side_effect = [
        SimpleNamespace(state="waiting"), SimpleNamespace(state="stable"),
    ]

    CameraWindow._request_obstruction_baseline_reset(window)
    CameraWindow._sample_obstruction(window)
    settling.observe.assert_not_called()
    window._latest_frame = object()
    CameraWindow._sample_obstruction(window)
    CameraWindow._sample_obstruction(window)
    assert settling.observe.call_count == 1
    assert CameraWindow._obstruction_blocks(window)
    gate.replace_baseline.assert_not_called()
    window._vision_tools.observe_gameplay_obstruction.assert_not_called()

    if timeout:
        now = 6.0
    else:
        window._latest_frame = object()
    CameraWindow._sample_obstruction(window)
    assert window._obstruction_baseline_deadline is None
    if timeout:
        assert CameraWindow._obstruction_blocks(window)
        gate.replace_baseline.assert_not_called()
        assert "not reset" in window._projector_status.setText.call_args.args[0]
    else:
        gate.replace_baseline.assert_called_once_with(
            window._latest_frame, window._calibration_result.mapping.camera_grid,
        )
        assert not CameraWindow._obstruction_blocks(window)
        assert not window._obstruction_detected
    window._reference_move_tracker.set_reference.assert_not_called()


def test_obstruction_baseline_replacement_recovers_then_detects_new_crossing() -> None:
    import numpy as np

    from src.chess_camera.whole_board_tools import _GameplayObstruction

    axis = np.linspace(160, 480, 9, dtype=np.float32)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1)
    original = np.full((640, 640, 3), 110, dtype=np.uint8)
    changed = original.copy()
    changed[95:295, 230:365] = 30
    new_crossing = changed.copy()
    new_crossing[320:435, 405:565] = 20
    gate = _GameplayObstruction()
    gate.replace_baseline(original, grid)
    assert gate.observe(changed, grid, collect_images=True)[0]
    gate.replace_baseline(changed, grid)
    assert gate.observe(changed.copy(), grid, collect_images=True) == (False, ())
    assert gate.observe(new_crossing, grid, collect_images=True)[0]


def test_offline_board_clicks_play_both_sides_without_camera() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    game = LegalGame()
    initial_fen = game.fen
    now = [0.0]
    clock = OfflineClock(600_000, 5_000, clock=lambda: now[0])
    clock.start("white")
    window = SimpleNamespace(
        _game_mode="offline-game",
        _lichess_game_controller=None,
        _exclusive_board_diagnostic_active=False,
        _offline_board_selection=None,
        _offline_camera_paused=False,
        _legal_game=game,
        _offline_undo_game=None,
        _offline_undo_clocks=[],
        _offline_clock=clock,
        _offline_clock_enabled=True,
        _persist_offline_clock=MagicMock(),
        _refresh_offline_clock_display=MagicMock(),
        _calibrator=SimpleNamespace(active=False),
        _latest_frame=None,
        _calibration_result=None,
        _reset_to_start_requested=False,
        _offline_restore_requested=False,
        _offline_turn_inference_pending=False,
        _reconciliation_requested=False,
        _illegal_correction_projection_active=False,
        _startup_offline_reference_refresh_pending=True,
        _activate_offline_after_reset=False,
        _pending_promotion_selection=None,
        _offline_move_marking_active=False,
        _reconciliation_blackout_pending=False,
        _reference_move_tracker=MagicMock(),
        _occupancy_detector=MagicMock(),
        _board_widget=MagicMock(),
        _piece_status=MagicMock(),
        _occupancy_status=MagicMock(),
        _persist_piece_position=MagicMock(),
        _persist_move_reference=MagicMock(),
        _persist_game_state=MagicMock(),
        _update_turn_indicator=MagicMock(),
        _sync_game_mode_actions=MagicMock(),
        _project_offline_accepted_move=MagicMock(),
    )
    window._offline_clock_move_accepted = (
        lambda: CameraWindow._offline_clock_move_accepted(window)
    )

    CameraWindow._board_square_clicked(window, 1, 4)
    assert window._offline_board_selection is None
    CameraWindow._board_square_clicked(window, 6, 4)
    CameraWindow._board_square_clicked(window, 3, 4)
    assert game.fen == initial_fen
    assert not window._offline_camera_paused

    now[0] = 2.0
    CameraWindow._board_square_clicked(window, 4, 4)
    after_white_fen = game.fen
    assert game.status.turn == "black"
    assert game.position[(4, 4)] == "P"
    assert window._offline_camera_paused
    window._reference_move_tracker.clear.assert_called_once_with()

    CameraWindow._update_occupancy(window)
    assert "Camera tracking paused" in window._occupancy_status.setText.call_args.args[0]
    now[0] = 6.0
    CameraWindow._board_square_clicked(window, 1, 4)
    CameraWindow._board_square_clicked(window, 3, 4)
    assert game.status.turn == "white"
    assert game.position[(3, 4)] == "p"
    assert window._offline_camera_paused
    assert not window._offline_restore_requested
    window._occupancy_detector.observe.assert_not_called()
    window._reference_move_tracker.set_reference.assert_not_called()
    window._persist_piece_position.assert_not_called()
    window._persist_move_reference.assert_not_called()
    window._project_offline_accepted_move.assert_not_called()
    assert window._persist_game_state.call_count == 2
    assert clock.snapshot().active_player == "white"

    now[0] = 8.0
    assert CameraWindow._can_undo_offline_move(window)
    CameraWindow._undo_last_offline_move(window)
    assert game.fen == after_white_fen
    assert window._offline_camera_paused
    window._board_widget.set_pieces.assert_called_with(game.position)
    window._board_widget.set_last_move.assert_called_with(None)
    window._reference_move_tracker.clear.assert_called()
    assert window._persist_game_state.call_count == 3
    restored_clock = clock.snapshot()
    assert (restored_clock.white_time_ms, restored_clock.black_time_ms) == (608_000, 601_000)
    assert restored_clock.active_player == "black"
    assert restored_clock.running

    CameraWindow._undo_last_offline_move(window)
    assert game.fen == initial_fen
    restored_clock = clock.snapshot()
    assert (restored_clock.white_time_ms, restored_clock.black_time_ms) == (603_000, 605_000)
    assert restored_clock.active_player == "white"
    assert restored_clock.running
    assert not CameraWindow._can_undo_offline_move(window)


def test_lichess_board_click_retains_square_projection() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    window = SimpleNamespace(
        _game_mode="offline-game",
        _lichess_game_controller=object(),
        _project_board_square=MagicMock(),
    )
    CameraWindow._board_square_clicked(window, 6, 4)
    window._project_board_square.assert_called_once_with(6, 4)


def test_start_offline_from_current_position_waits_for_first_move() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.chess_camera.chess_position import PiecePositionSynchronizer

    game = LegalGame()
    game.apply_move((6, 4), (4, 4))
    synchronizer = PiecePositionSynchronizer()
    synchronizer.restore(game.position)
    window = SimpleNamespace(
        _piece_synchronizer=synchronizer,
        _pending_offline_restore_game=LegalGame(),
        _offline_mode_recovery_error="mismatch",
        _offline_restore_requested=True,
        _automatic_start_reset_recovery=True,
        _activate_offline_after_reset=True,
        _legal_game=LegalGame(),
        _pending_offline_games=None,
        _offline_turn_inference_pending=False,
        _game_mode="diagnostic",
        _game_mode_selector=MagicMock(),
        _sync_game_mode_actions=MagicMock(),
        _board_widget=MagicMock(),
        _last_rejected_move=((6, 4), (4, 4)),
        _reference_move_tracker=MagicMock(),
        _persist_game_state=MagicMock(),
        _update_turn_indicator=MagicMock(),
        _piece_status=MagicMock(),
        _begin_physical_reconciliation=MagicMock(),
        _queue_clean_reconciliation_reference_capture=MagicMock(),
    )

    CameraWindow._start_offline_game_from_current_position(window)

    assert window._game_mode == "offline-game"
    assert window._offline_turn_inference_pending is True
    assert window._pending_offline_games is not None
    window._persist_game_state.assert_called_once_with()
    window._begin_physical_reconciliation.assert_called_once_with(
        "Current Offline position accepted; preparing a clean move reference."
    )
    window._queue_clean_reconciliation_reference_capture.assert_called_once_with()


def test_start_offline_from_standard_position_keeps_white_to_move() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.chess_camera.chess_position import PiecePositionSynchronizer

    synchronizer = PiecePositionSynchronizer()
    synchronizer.restore(LegalGame().position)
    window = SimpleNamespace(
        _piece_synchronizer=synchronizer,
        _pending_offline_restore_game=None,
        _offline_mode_recovery_error=None,
        _offline_restore_requested=False,
        _automatic_start_reset_recovery=False,
        _activate_offline_after_reset=False,
        _legal_game=LegalGame(),
        _pending_offline_games=None,
        _offline_turn_inference_pending=True,
        _game_mode="diagnostic",
        _game_mode_selector=MagicMock(),
        _sync_game_mode_actions=MagicMock(),
        _board_widget=MagicMock(),
        _last_rejected_move=None,
        _reference_move_tracker=MagicMock(),
        _persist_game_state=MagicMock(),
        _update_turn_indicator=MagicMock(),
        _piece_status=MagicMock(),
        _begin_physical_reconciliation=MagicMock(),
        _queue_clean_reconciliation_reference_capture=MagicMock(),
    )

    CameraWindow._start_offline_game_from_current_position(window)

    assert window._offline_turn_inference_pending is False
    assert window._pending_offline_games is None
    assert window._legal_game.status.turn == "white"
    window._queue_clean_reconciliation_reference_capture.assert_called_once_with()


def test_saved_offline_position_restore_commits_after_occupancy_match() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np

    from src.chess_camera.chess_position import (
        PiecePositionSynchronizer,
        starting_occupied_squares,
    )

    game = LegalGame()
    synchronizer = PiecePositionSynchronizer()
    tracker = MagicMock()
    window = SimpleNamespace(
        _legal_game=game,
        _latest_frame=np.zeros((20, 20, 3), dtype=np.uint8),
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(
                camera_grid=np.zeros((9, 9, 2), dtype=np.float32)
            )
        ),
        _piece_synchronizer=synchronizer,
        _reference_move_tracker=tracker,
        _board_quarter_turns=0,
        _offline_restore_requested=True,
        _board_widget=MagicMock(),
        _persist_piece_position=MagicMock(),
        _persist_move_reference=MagicMock(),
        _persist_game_state=MagicMock(),
        _piece_status=MagicMock(),
        _occupancy_status=MagicMock(),
    )

    CameraWindow._update_offline_position_restore(window, frozenset())
    assert window._offline_restore_requested
    tracker.set_reference.assert_not_called()

    CameraWindow._update_offline_position_restore(
        window,
        starting_occupied_squares(),
    )

    assert not window._offline_restore_requested
    assert synchronizer.position == game.position
    tracker.set_reference.assert_called_once()
    window._persist_game_state.assert_called_once_with()


@pytest.mark.parametrize(
    ("physical_start", "operator_confirmed"),
    [(False, False), (True, False), (False, True)],
)
def test_offline_camera_pause_checks_saved_game_and_automatic_reset(
    monkeypatch, physical_start: bool, operator_confirmed: bool,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np

    from src.chess_camera.chess_position import PiecePositionSynchronizer, starting_occupied_squares
    from src.chess_camera.occupancy import OccupancyResult, OccupancyUpdate

    game = LegalGame()
    game.apply_move((6, 4), (4, 4))
    before_correction = game.position
    game.apply_move((1, 3), (3, 3))
    fen = game.fen
    grid = np.zeros((9, 9, 2), dtype=np.float32)
    window = SimpleNamespace(
        _legal_game=game,
        _game_mode="offline-game",
        _lichess_game_controller=None,
        _offline_camera_paused=True,
        _exclusive_board_diagnostic_active=False,
        _offline_resync_last_frame=None,
        _offline_restore_requested=False,
        _automatic_start_reset_recovery=False,
        _reset_to_start_requested=False,
        _calibration_result=SimpleNamespace(mapping=SimpleNamespace(camera_grid=grid)),
        _calibrator=SimpleNamespace(active=False),
        _camera_geometry_ready=True,
        _lichess_guidance_projection_active=False,
        _illegal_correction_projection_active=False,
        _startup_offline_reference_refresh_pending=False,
        _activate_offline_after_reset=False,
        _pending_promotion_selection=None,
        _illegal_correction_blackout_pending=False,
        _offline_move_marking_active=False,
        _offline_move_marking_blackout_pending=False,
        _lichess_guidance_blackout_pending=False,
        _reconciliation_blackout_pending=False,
        _alignment_monitor=SimpleNamespace(output_mode="black"),
        _detect_current_board_orientation=MagicMock(),
        _board_orientation_needs_detection=False,
        _obstruction_blocks=MagicMock(return_value=True),
        _occupancy_detector=SimpleNamespace(
            model=SimpleNamespace(occupancy_threshold=0.5, occupancy_uncertainty=0.05),
            observe=MagicMock(),
            reset_observations=MagicMock(),
        ),
        _board_quarter_turns=0,
        _gameplay_occupancy_refresh_pending=False,
        _piece_side_orientation_needs_detection=False,
        _reconciliation_requested=False,
        _piece_synchronizer=PiecePositionSynchronizer(),
        _complete_starting_position_reset=MagicMock(),
        _offline_clock=MagicMock(),
        _game_mode_selector=MagicMock(),
        _sync_game_mode_actions=MagicMock(),
        _update_turn_indicator=MagicMock(),
        _reference_move_tracker=MagicMock(),
        _board_widget=MagicMock(),
        _persist_piece_position=MagicMock(),
        _persist_move_reference=MagicMock(),
        _persist_game_state=MagicMock(),
        _piece_status=MagicMock(),
        _occupancy_status=MagicMock(),
    )
    window._update_offline_position_restore = (
        lambda occupied: CameraWindow._update_offline_position_restore(window, occupied)
    )
    window._detect_automatic_starting_position = (
        lambda update: CameraWindow._detect_automatic_starting_position(window, update)
    )
    window._complete_starting_position_reset.side_effect = (
        lambda occupied: CameraWindow._complete_starting_position_reset(window, occupied)
    )
    side_check = MagicMock(return_value=False)
    monkeypatch.setattr(CameraWindow, "_resolve_starting_piece_side", side_check)
    detector = window._occupancy_detector

    def observe(occupied, *, uncertain_d5: bool = False) -> None:
        labels = np.full((8, 8), "empty", dtype="<U8")
        for square in occupied:
            labels[square] = "occupied"
        scores = np.where(labels == "occupied", 0.99, 0.01).astype(np.float32)
        if uncertain_d5:
            scores[3, 3] = 0.5
        detector.observe.return_value = OccupancyUpdate(
            "stable", 3, 3, OccupancyResult(labels, scores),
        )
        window._latest_frame = np.zeros((20, 20, 3), dtype=np.uint8)
        CameraWindow._update_occupancy(window)

    observe(game.position)
    detector.observe.assert_not_called()
    window._obstruction_blocks.return_value = False
    observe(before_correction)
    assert "d7" in window._piece_status.setText.call_args.args[0]
    CameraWindow._update_occupancy(window)
    detector.observe.assert_called_once()

    observe(game.position, uncertain_d5=True)
    assert window._offline_camera_paused
    assert not window._offline_restore_requested
    window._reference_move_tracker.set_reference.assert_not_called()
    window._persist_game_state.assert_not_called()

    if physical_start:
        starting = starting_occupied_squares()
        observe(starting)
        side_check.assert_called_once_with(window, starting)
        window._complete_starting_position_reset.assert_called_once_with(starting)
        assert not window._offline_camera_paused
        assert game.fen == LegalGame().fen
        window._offline_clock.reset.assert_called_once_with("white")
        window._reference_move_tracker.set_reference.assert_called_once_with(
            window._latest_frame, grid, 0,
        )
        window._persist_game_state.assert_called_once_with()
        assert "Starting position detected automatically" in window._piece_status.setText.call_args.args[0]
        return

    if operator_confirmed:
        CameraWindow._request_offline_board_confirmation(window)
        observation_count = detector.observe.call_count
        CameraWindow._update_occupancy(window)  # The frame visible when clicked is too old.
        window._reference_move_tracker.set_reference.assert_not_called()
        window._obstruction_blocks.return_value = True
        observe(before_correction)
        window._reference_move_tracker.set_reference.assert_not_called()
        window._obstruction_blocks.return_value = False
        observe(before_correction)
        assert detector.observe.call_count == observation_count + 1
        assert window._offline_resync_confirmation is None
        assert "confirmed by operator" in window._occupancy_status.setText.call_args.args[0]
    else:
        observe(game.position)
    assert not window._offline_camera_paused
    assert game.fen == fen
    assert game.status.turn == "white"
    assert window._piece_synchronizer.position == game.position
    window._offline_clock.reset.assert_not_called()
    window._reference_move_tracker.set_reference.assert_called_once_with(
        window._latest_frame, grid, 0,
    )
    window._persist_game_state.assert_called_once_with()
    window._complete_starting_position_reset.assert_not_called()


@pytest.mark.parametrize("lichess_layout_active", [False, True])
def test_normal_close_persists_main_window_geometry(
    lichess_layout_active: bool,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from PySide6.QtCore import QByteArray
    from PySide6.QtGui import QCloseEvent

    settings = MagicMock()
    geometry = QByteArray(b"saved-geometry")
    window = SimpleNamespace(
        _lichess_ai_creation_thread=None,
        _lichess_game_action_thread=None,
        _lichess_submission_thread=None,
        _lichess_worker=None,
        _lichess_thread=None,
        _lichess_layout_active=lichess_layout_active,
        _settings=settings,
        saveGeometry=MagicMock(return_value=geometry),
        screen=MagicMock(return_value=None),
        _calibrator=MagicMock(),
        _alignment_monitor=MagicMock(),
        _camera=None,
        _camera_awake_inhibitor=MagicMock(),
        _projector_window=MagicMock(),
        _runtime_diagnostics=MagicMock(),
    )
    event = QCloseEvent()

    CameraWindow.closeEvent(window, event)

    window._camera_awake_inhibitor.release.assert_called_once_with()
    if lichess_layout_active:
        settings.setValue.assert_not_called()
        settings.sync.assert_not_called()
    else:
        settings.setValue.assert_called_once_with(
            "window/main_geometry",
            geometry,
        )
        settings.sync.assert_called_once_with()
    window._runtime_diagnostics.close.assert_called_once_with()
    assert event.isAccepted()


def test_lichess_game_state_message_reports_clocks_and_result() -> None:
    state = LichessGameState(
        (),
        "unused",
        "black",
        65000,
        9000,
        0,
        0,
        "started",
        None,
        "*",
    )

    assert _format_lichess_clock(-1) == "0:00"
    assert _lichess_game_state_message(state) == (
        "Lichess: Black to move; White 1:05, Black 0:09; "
        "status started; result *."
    )

    assert _lichess_turn_indicator_state(state) == (
        "#000000",
        "Black to move physically",
    )
    assert _lichess_turn_indicator_state(state, "white") == (
        "#ffffff",
        "White to move physically",
    )


def test_projected_lichess_clocks_use_fixed_minute_width() -> None:
    assert _format_projected_lichess_clock(9 * 60_000 + 42_000) == "09:42"
    assert _format_projected_lichess_clock(10 * 60_000 + 5_000) == "10:05"


def test_lichess_clocks_show_hours_above_one_hour() -> None:
    assert _format_lichess_clock(59 * 60_000 + 59_000) == "59:59"
    assert _format_lichess_clock(60 * 60_000) == "1.00:00"
    assert _format_lichess_clock(89 * 60_000 + 20_000) == "1.29:20"
    assert _format_projected_lichess_clock(89 * 60_000 + 20_000) == (
        "1.29:20"
    )


def test_displayed_lichess_clock_counts_down_only_active_player() -> None:
    white_to_move = LichessGameState(
        (),
        "unused",
        "white",
        65000,
        9000,
        0,
        0,
        "started",
        None,
        "*",
    )
    black_to_move = LichessGameState(
        (),
        "unused",
        "black",
        65000,
        9000,
        0,
        0,
        "started",
        None,
        "*",
    )

    assert _displayed_lichess_clock_state(
        white_to_move,
        elapsed_ms=2500,
        clocks_available=True,
    ) == replace(white_to_move, white_time_ms=62500)
    assert _displayed_lichess_clock_state(
        black_to_move,
        elapsed_ms=12000,
        clocks_available=True,
    ) == replace(black_to_move, black_time_ms=0)


def test_displayed_lichess_clock_preserves_non_counting_states() -> None:
    active = LichessGameState(
        (),
        "unused",
        "white",
        65000,
        9000,
        0,
        0,
        "started",
        None,
        "*",
    )
    terminal = replace(
        active,
        white_time_ms=0,
        status="outoftime",
        winner="black",
        result="0-1",
    )

    assert _displayed_lichess_clock_state(
        active,
        elapsed_ms=5000,
        clocks_available=False,
    ) is active
    assert _displayed_lichess_clock_state(
        terminal,
        elapsed_ms=5000,
        clocks_available=True,
    ) is terminal


def test_lichess_clock_refresh_updates_labels_from_monotonic_elapsed_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    state = LichessGameState(
        (),
        "unused",
        "white",
        65000,
        9000,
        0,
        0,
        "started",
        None,
        "*",
    )
    game = LichessGameFull(
        "game1234",
        "unused",
        LichessPlayer("white", "Local", 1510),
        LichessPlayer("black", "Remote", 1490),
        state,
    )
    window = SimpleNamespace(
        _latest_lichess_game=game,
        _lichess_clock_snapshot_monotonic=10.0,
        _lichess_clocks_available=True,
        _lichess_black_clock=MagicMock(),
        _lichess_white_clock=MagicMock(),
        _update_projected_lichess_clocks=MagicMock(),
        _displayed_lichess_game=(
            lambda: CameraWindow._displayed_lichess_game(window)
        ),
    )
    monkeypatch.setattr(
        "src.chess_camera.camera_app.monotonic",
        lambda: 12.5,
    )

    CameraWindow._refresh_lichess_clock_display(window)

    window._lichess_black_clock.setText.assert_called_once_with(
        "Black clock: 0:09"
    )
    window._lichess_white_clock.setText.assert_called_once_with(
        "White clock: 1:02"
    )
    window._update_projected_lichess_clocks.assert_called_once()
    projected_game = (
        window._update_projected_lichess_clocks.call_args.args[0]
    )
    assert projected_game.state.white_time_ms == 62500
    assert projected_game.state.black_time_ms == 9000
    assert window._latest_lichess_game.state is state


@pytest.mark.parametrize(("initial_fen", "moves", "fen", "notation"), [
    (
        "startpos",
        ("e2e4", "g8f6"),
        "rnbqkb1r/pppppppp/5n2/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 1 2",
        "Ng8-f6",
    ),
    (
        "4k3/8/8/8/8/8/p7/1R2K3 b - - 0 1",
        ("a2b1q",),
        "4k3/8/8/8/8/8/8/1q2K3 w - - 0 2",
        "a2xb1=Q",
    ),
])
def test_browser_clocks_are_projected_without_changing_server_state(
    initial_fen: str, moves: tuple[str, ...], fen: str, notation: str,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.chess_camera.lichess_browser_clocks import BrowserClocks

    state = LichessGameState(
        moves, fen, "white", 65000, 9000, 0, 0, "started", None, "*"
    )
    game = LichessGameFull(
        "game1234", initial_fen,
        LichessPlayer("white", "Local", 1510),
        LichessPlayer("black", "Remote", 1490), state,
    )
    reader = SimpleNamespace(
        game_id=game.game_id,
        snapshot=MagicMock(
            return_value=(BrowserClocks("00:59.4", "01:02:03", 0), "")
        ),
    )
    window = SimpleNamespace(
        _browser_clock_reader=reader,
        _lichess_game_id=game.game_id,
        _lichess_clocks_available=True,
        _lichess_clock_snapshot_monotonic=10.0,
        _calibration_result=object(),
        _board_orientation_needs_detection=False,
        _piece_side_orientation_needs_detection=False,
        _projector_window=MagicMock(),
        _board_quarter_turns=0,
        _lichess_black_clock=MagicMock(),
        _lichess_white_clock=MagicMock(),
        _displayed_lichess_game=lambda: game,
        _update_projected_lichess_clocks=lambda *args, **kwargs: (
            CameraWindow._update_projected_lichess_clocks(window, *args, **kwargs)
        ),
    )

    CameraWindow._refresh_lichess_clock_display(window)

    window._projector_window.set_edge_clocks.assert_called_once_with(
        "00:59.4", "1.02:03", board_quarter_turns=0,
        result=None, expired_player=None, last_move=("black", notation), illegal_player=None,
    )
    reader.snapshot.assert_called_once()
    assert game.state is state


def test_lichess_clock_display_slews_across_source_changes_and_shows_final_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.chess_camera.lichess_browser_clocks import BrowserClocks

    now = 10.0
    monkeypatch.setattr("src.chess_camera.camera_app.monotonic", lambda: now)
    state = LichessGameState(
        (), "unused", "white", 600000, 594000, 0, 0, "started", None, "*"
    )
    game = LichessGameFull(
        "game1234", "unused",
        LichessPlayer("white", "Local", 1510),
        LichessPlayer("black", "Remote", 1490), state,
    )
    reader = SimpleNamespace(
        game_id=game.game_id,
        snapshot=MagicMock(return_value=(BrowserClocks("10:00", "9:46", now), "")),
    )
    window = SimpleNamespace(
        _latest_lichess_game=game,
        _lichess_game_id=game.game_id,
        _browser_clock_reader=reader,
        _lichess_clocks_available=True,
        _lichess_clock_snapshot_monotonic=now,
        _lichess_black_clock=MagicMock(),
        _lichess_white_clock=MagicMock(),
        _lichess_black_player=MagicMock(),
        _lichess_white_player=MagicMock(),
        _lichess_game_information_status=MagicMock(),
        _displayed_lichess_game=lambda: CameraWindow._displayed_lichess_game(window),
        _calibration_result=object(),
        _board_orientation_needs_detection=False,
        _piece_side_orientation_needs_detection=False,
        _projector_window=MagicMock(),
        _board_quarter_turns=0,
        _update_projected_lichess_clocks=lambda *args, **kwargs: (
            CameraWindow._update_projected_lichess_clocks(window, *args, **kwargs)
        ),
    )

    def update(game: LichessGameFull) -> None:
        window._latest_lichess_game = game
        CameraWindow._update_lichess_game_information(window, game, clocks_available=True)

    def check_black(text: str) -> None:
        window._lichess_black_clock.setText.assert_called_with(f"Black clock: {text}")
        assert window._projector_window.set_edge_clocks.call_args.args[1] == text.zfill(5)

    update(game)
    check_black("9:46")
    reader.snapshot.return_value = (None, "stale")
    update(game)
    check_black("9:46")
    for _ in range(4):
        now += 0.25
        CameraWindow._refresh_lichess_clock_display(window)
    assert window._lichess_clock_display.black_ms == 586250
    assert window._lichess_clock_display.white_ms == 599000
    for _ in range(124):
        now += 0.25
        CameraWindow._refresh_lichess_clock_display(window)
    check_black("9:54")

    reader.snapshot.return_value = (BrowserClocks("9:28", "9:46", now), "")
    CameraWindow._refresh_lichess_clock_display(window)
    check_black("9:54")
    now += 0.25
    CameraWindow._refresh_lichess_clock_display(window)
    assert window._lichess_clock_display.black_ms == 593937.5
    for _ in range(127):
        now += 0.25
        CameraWindow._refresh_lichess_clock_display(window)
    assert window._lichess_clock_display.black_ms == 586000

    terminal = replace(
        game, state=replace(state, black_time_ms=580000, status="outoftime",
                            winner="black", result="0-1"),
    )
    update(terminal)
    check_black("9:40")
    window._lichess_white_clock.setText.assert_called_with("White clock: 0:00")
    assert window._projector_window.set_edge_clocks.call_args.kwargs["expired_player"] == "white"

    update(replace(game, game_id="game5678"))
    check_black("9:54")


def test_browser_clock_fallback_after_game_switch() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    game = LichessGameFull(
        "game1234", "unused",
        LichessPlayer("white", "Local", 1510),
        LichessPlayer("black", "Remote", 1490),
        LichessGameState(
            (), "unused", "white", 65000, 9000, 0, 0, "started", None, "*"
        ),
    )
    reader = SimpleNamespace(game_id="oldgame1", snapshot=MagicMock())
    window = SimpleNamespace(
        _browser_clock_reader=reader,
        _lichess_game_id=game.game_id,
    )

    clocks, reason = CameraWindow._browser_clock_values(window, game)

    assert clocks is None
    assert reason == "browser clocks unavailable"
    reader.snapshot.assert_not_called()


@pytest.mark.parametrize(
    (
        "winner",
        "result",
        "white_clock",
        "black_clock",
        "projected_result",
        "expired_player",
    ),
    (
        ("black", "0-1", "00:00", "10:10", "0-1", "white"),
        ("white", "1-0", "02:05", "00:00", "1-0", "black"),
    ),
)
def test_time_forfeit_keeps_projected_clocks_and_replaces_turn_dots(
    winner: PlayerColor,
    result: str,
    white_clock: str,
    black_clock: str,
    projected_result: str,
    expired_player: PlayerColor,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    game = LichessGameFull(
        "timeout1",
        "unused",
        LichessPlayer("white", "Local", 1510),
        LichessPlayer("black", "Remote", 1490),
        LichessGameState(
            (),
            "unused",
            "white",
            125000,
            610000,
            5000,
            5000,
            "outoftime",
            winner,
            result,
        ),
    )
    window = SimpleNamespace(
        _lichess_clocks_available=True,
        _lichess_clock_snapshot_monotonic=None,
        _calibration_result=object(),
        _board_orientation_needs_detection=False,
        _piece_side_orientation_needs_detection=False,
        _projector_window=MagicMock(),
        _board_quarter_turns=2,
    )

    CameraWindow._update_projected_lichess_clocks(window, game)

    window._projector_window.set_edge_clocks.assert_called_once_with(
        white_clock,
        black_clock,
        board_quarter_turns=2,
        result=projected_result,
        expired_player=expired_player,
        last_move=None,
        illegal_player=None,
    )


def test_agreed_draw_keeps_stopped_projected_clocks_and_replaces_turn_dot(
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    game = LichessGameFull(
        "draw1",
        "unused",
        LichessPlayer("white", "Local", 1510),
        LichessPlayer("black", "Remote", 1490),
        LichessGameState(
            (),
            "unused",
            "black",
            314000,
            157000,
            5000,
            5000,
            "draw",
            None,
            "1/2-1/2",
        ),
    )
    window = SimpleNamespace(
        _lichess_clocks_available=True,
        _lichess_clock_snapshot_monotonic=None,
        _calibration_result=object(),
        _board_orientation_needs_detection=False,
        _piece_side_orientation_needs_detection=False,
        _projector_window=MagicMock(),
        _board_quarter_turns=3,
    )

    CameraWindow._update_projected_lichess_clocks(window, game)

    window._projector_window.set_edge_clocks.assert_called_once_with(
        "05:14",
        "02:37",
        board_quarter_turns=3,
        result="1/2-1/2",
        expired_player=None,
        last_move=None,
        illegal_player=None,
    )


def test_resignation_keeps_stopped_projected_clocks_and_shows_result() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    game = LichessGameFull(
        "resigned1",
        "unused",
        LichessPlayer("white", "Local", 1510),
        LichessPlayer("black", "Remote", 1490),
        LichessGameState(
            (),
            "unused",
            "white",
            284000,
            600000,
            0,
            0,
            "resign",
            "black",
            "0-1",
        ),
    )
    window = SimpleNamespace(
        _lichess_clocks_available=True,
        _lichess_clock_snapshot_monotonic=None,
        _calibration_result=object(),
        _board_orientation_needs_detection=False,
        _piece_side_orientation_needs_detection=False,
        _projector_window=MagicMock(),
        _board_quarter_turns=1,
    )

    CameraWindow._update_projected_lichess_clocks(window, game)

    window._projector_window.set_edge_clocks.assert_called_once_with(
        "04:44",
        "10:00",
        board_quarter_turns=1,
        result="0-1",
        expired_player=None,
        last_move=None,
        illegal_player=None,
    )


def test_terminal_lichess_result_projects_without_available_clocks() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    game = LichessGameFull(
        "mate1",
        "unused",
        LichessPlayer("white", "Local", 1510),
        LichessPlayer("black", "Remote", 1490),
        LichessGameState(
            (),
            "unused",
            "white",
            0,
            0,
            0,
            0,
            "mate",
            "black",
            "0-1",
        ),
    )
    window = SimpleNamespace(
        _lichess_clocks_available=False,
        _lichess_clock_snapshot_monotonic=None,
        _calibration_result=object(),
        _board_orientation_needs_detection=False,
        _piece_side_orientation_needs_detection=False,
        _projector_window=MagicMock(),
        _board_quarter_turns=2,
    )

    CameraWindow._update_projected_lichess_clocks(window, game)

    window._projector_window.set_edge_clocks.assert_called_once_with(
        None,
        None,
        board_quarter_turns=2,
        result="0-1",
    )


def test_successful_resignation_immediately_sets_authoritative_result() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    state = LichessGameState(
        (),
        "unused",
        "white",
        284000,
        600000,
        0,
        0,
        "started",
        None,
        "*",
    )
    game = LichessGameFull(
        "resigned1",
        "unused",
        LichessPlayer("white", "Local", 1510),
        LichessPlayer("black", "Remote", 1490),
        state,
    )
    window = SimpleNamespace(
        _lichess_game_id="resigned1",
        _lichess_player_color="white",
        _latest_lichess_state=state,
        _latest_lichess_game=game,
        _lichess_clocks_available=True,
        _resign_requested_game_id=None,
        _pending_lichess_game_action="resign",
        _lichess_status=MagicMock(),
        _record_runtime_diagnostic=MagicMock(),
        _update_lichess_game_control_buttons=MagicMock(),
        _update_lichess_board=MagicMock(),
        _update_lichess_game_information=MagicMock(),
    )
    window._apply_successful_lichess_resignation = lambda game_id: (
        CameraWindow._apply_successful_lichess_resignation(window, game_id)
    )
    window._apply_authoritative_lichess_terminal_result = (
        lambda game_id, **kwargs: (
            CameraWindow._apply_authoritative_lichess_terminal_result(
                window,
                game_id,
                **kwargs,
            )
        )
    )

    CameraWindow._lichess_game_action_succeeded(
        window,
        "resigned1",
        "resign",
    )

    assert window._latest_lichess_state.status == "resign"
    assert window._latest_lichess_state.winner == "black"
    assert window._latest_lichess_state.result == "0-1"
    assert window._latest_lichess_game.state is window._latest_lichess_state
    window._update_lichess_game_information.assert_called_once_with(
        window._latest_lichess_game,
        clocks_available=True,
    )
    window._lichess_status.setText.assert_called_once_with(
        "Lichess resignation accepted; result 0-1."
    )
    assert (
        window._record_runtime_diagnostic.call_args.args[0]
        == "lichess-game-action-succeeded"
    )


def test_successful_draw_acceptance_immediately_sets_draw_result() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    state = LichessGameState(
        (),
        "unused",
        "black",
        284000,
        600000,
        0,
        0,
        "started",
        None,
        "*",
        black_draw_offer=True,
    )
    game = LichessGameFull(
        "drawn1",
        "unused",
        LichessPlayer("white", "Local", 1510),
        LichessPlayer("black", "Remote", 1490),
        state,
    )
    window = SimpleNamespace(
        _lichess_game_id="drawn1",
        _latest_lichess_state=state,
        _latest_lichess_game=game,
        _lichess_clocks_available=True,
        _responded_draw_offer_game_id=None,
        _pending_lichess_game_action="accept-draw",
        _lichess_status=MagicMock(),
        _record_runtime_diagnostic=MagicMock(),
        _update_lichess_game_control_buttons=MagicMock(),
        _update_lichess_board=MagicMock(),
        _update_lichess_game_information=MagicMock(),
    )
    window._apply_authoritative_lichess_terminal_result = (
        lambda game_id, **kwargs: (
            CameraWindow._apply_authoritative_lichess_terminal_result(
                window,
                game_id,
                **kwargs,
            )
        )
    )

    CameraWindow._lichess_game_action_succeeded(
        window,
        "drawn1",
        "accept-draw",
    )

    assert window._latest_lichess_state.status == "draw"
    assert window._latest_lichess_state.winner is None
    assert window._latest_lichess_state.result == "1/2-1/2"
    assert window._latest_lichess_game.state is window._latest_lichess_state
    window._update_lichess_game_information.assert_called_once_with(
        window._latest_lichess_game,
        clocks_available=True,
    )
    window._lichess_status.setText.assert_called_once_with(
        "Lichess draw offer accepted; result 1/2-1/2."
    )


def test_lichess_turn_indicator_reports_completed_game() -> None:
    state = LichessGameState(
        (),
        "unused",
        "white",
        0,
        0,
        0,
        0,
        "mate",
        "black",
        "0-1",
    )

    assert _lichess_turn_indicator_state(state) == (
        "#808080",
        "Lichess game over: 0-1",
    )
    assert _can_start_new_lichess_game(state)


def test_new_lichess_game_is_disabled_during_active_play() -> None:
    state = LichessGameState(
        (),
        "unused",
        "white",
        60000,
        60000,
        0,
        0,
        "started",
        None,
        "*",
    )

    assert not _can_start_new_lichess_game(state)
    assert _can_start_new_lichess_game(None)


def test_draw_and_resign_controls_enable_for_active_game() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    state = LichessGameState(
        (),
        "unused",
        "white",
        60000,
        60000,
        0,
        0,
        "started",
        None,
        "*",
    )
    draw_button = MagicMock()
    resign_button = MagicMock()
    window = SimpleNamespace(
        _lichess_client=object(),
        _lichess_game_id="game1234",
        _latest_lichess_game=None,
        _latest_lichess_state=state,
        _lichess_game_action_thread=None,
        _pending_lichess_game_action=None,
        _draw_offer_game_id=None,
        _responded_draw_offer_game_id=None,
        _lichess_draw_offer_state_available=True,
        _lichess_player_color="white",
        _abort_requested_game_id=None,
        _resign_requested_game_id=None,
        _lichess_draw_button=draw_button,
        _lichess_accept_draw_button=MagicMock(),
        _lichess_decline_draw_button=MagicMock(),
        _lichess_abort_button=MagicMock(),
        _lichess_resign_button=resign_button,
    )

    CameraWindow._update_lichess_game_control_buttons(window)

    draw_button.setEnabled.assert_called_once_with(True)
    resign_button.setEnabled.assert_called_once_with(True)


def test_incoming_draw_offer_shows_accept_and_decline_controls() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    state = LichessGameState(
        (),
        "unused",
        "white",
        60000,
        60000,
        0,
        0,
        "started",
        None,
        "*",
        False,
        True,
    )
    draw_button = MagicMock()
    accept_button = MagicMock()
    decline_button = MagicMock()
    window = SimpleNamespace(
        _lichess_client=object(),
        _lichess_game_id="game1234",
        _latest_lichess_game=None,
        _latest_lichess_state=state,
        _lichess_game_action_thread=None,
        _pending_lichess_game_action=None,
        _draw_offer_game_id=None,
        _responded_draw_offer_game_id=None,
        _lichess_draw_offer_state_available=True,
        _lichess_player_color="white",
        _abort_requested_game_id=None,
        _resign_requested_game_id=None,
        _lichess_draw_button=draw_button,
        _lichess_accept_draw_button=accept_button,
        _lichess_decline_draw_button=decline_button,
        _lichess_abort_button=MagicMock(),
        _lichess_resign_button=MagicMock(),
    )

    CameraWindow._update_lichess_game_control_buttons(window)

    draw_button.setVisible.assert_called_once_with(False)
    accept_button.setVisible.assert_called_once_with(True)
    decline_button.setVisible.assert_called_once_with(True)
    accept_button.setEnabled.assert_called_once_with(True)
    decline_button.setEnabled.assert_called_once_with(True)


def test_abort_is_available_only_during_standard_game_opening() -> None:
    state = LichessGameState(
        (),
        LegalGame().fen,
        "white",
        60000,
        60000,
        0,
        0,
        "started",
        None,
        "*",
    )
    standard = LichessGameFull(
        "game1234",
        LegalGame().fen,
        LichessPlayer("white", "Local", 1500),
        LichessPlayer("black", "Remote", 1500),
        state,
    )
    custom = LichessGameFull(
        "game1234",
        "8/8/8/8/8/8/8/K6k w - - 0 1",
        standard.white,
        standard.black,
        state,
    )

    assert _can_abort_lichess_game(standard)
    assert not _can_abort_lichess_game(
        LichessGameFull(
            standard.game_id,
            standard.initial_fen,
            standard.white,
            standard.black,
            LichessGameState(
                ("e2e4", "e7e5"),
                state.fen,
                "white",
                60000,
                60000,
                0,
                0,
                "started",
                None,
                "*",
            ),
        )
    )
    assert not _can_abort_lichess_game(custom)


def test_polling_message_reports_unavailable_correspondence_clocks() -> None:
    state = LichessGameState(
        (),
        "unused",
        "white",
        0,
        0,
        0,
        0,
        "started",
        None,
        "*",
    )
    snapshot = LichessPollingSnapshot(
        LichessGameFull(
            "oozTO3xk",
            "unused",
            LichessPlayer("white", "Meine", 1500),
            LichessPlayer("black", "Stockfish level 1", None),
            state,
        ),
        False,
    )

    assert _lichess_polling_snapshot_message(snapshot) == (
        "Lichess game oozTO3xk: Meine (White) vs "
        "Stockfish level 1 (Black). White to move; "
        "clocks unavailable for this game; status started; result *. "
        "Connected by polling."
    )


def test_lichess_game_information_formats_players_and_unavailable_clocks(
) -> None:
    game = LichessGameFull(
        "oozTO3xk",
        "unused",
        LichessPlayer("white", "Meine", 1500),
        LichessPlayer("black", "Stockfish level 1", None),
        LichessGameState(
            (),
            "unused",
            "white",
            0,
            0,
            0,
            0,
            "started",
            None,
            "*",
        ),
    )

    assert _lichess_game_information(
        game,
        clocks_available=False,
    ) == (
        "Black: Stockfish level 1",
        "Black clock: --:--",
        "White: Meine (1500)",
        "White clock: --:--",
        "Status: started; White to move",
    )


def test_lichess_game_information_formats_completed_game() -> None:
    game = LichessGameFull(
        "game1234",
        "unused",
        LichessPlayer("white", "Local", 1510),
        LichessPlayer("black", "Remote", 1490),
        LichessGameState(
            (),
            "unused",
            "white",
            65000,
            0,
            0,
            0,
            "mate",
            "white",
            "1-0",
        ),
    )

    assert _lichess_game_information(
        game,
        clocks_available=True,
    ) == (
        "Black: Remote (1490)",
        "Black clock: 0:00",
        "White: Local (1510)",
        "White clock: 1:05",
        "Status: mate; result 1-0",
    )


def test_lichess_game_information_formats_time_forfeit() -> None:
    game = LichessGameFull(
        "timeout1",
        "unused",
        LichessPlayer("white", "Local", 1510),
        LichessPlayer("black", "Remote", 1490),
        LichessGameState(
            (),
            "unused",
            "white",
            0,
            610000,
            5000,
            5000,
            "outoftime",
            "black",
            "0-1",
        ),
    )

    assert _lichess_game_information(
        game,
        clocks_available=True,
    )[-1] == "Status: White lost on time; result 0-1"
    assert "White lost on time; result 0-1" in (
        _lichess_polling_snapshot_message(
            LichessPollingSnapshot(game, True)
        )
    )


def test_current_lichess_game_text_includes_runtime_details() -> None:
    game = LichessGameFull(
        "game1234",
        "unused",
        LichessPlayer("white", "Local", 1510),
        LichessPlayer("black", "Remote", 1490),
        LichessGameState(
            (),
            "unused",
            "white",
            65000,
            0,
            0,
            0,
            "mate",
            "white",
            "1-0",
        ),
    )

    assert _current_lichess_game_text(
        game,
        clocks_available=True,
        synchronization_status="Final move awaiting physical confirmation.",
    ) == (
        "Game ID: game1234\n"
        "Black: Remote (1490)\n"
        "Black clock: 0:00\n"
        "White: Local (1510)\n"
        "White clock: 1:05\n"
        "Status: mate; result 1-0\n"
        "Physical synchronization: "
        "Final move awaiting physical confirmation."
    )


def test_ongoing_game_label_identifies_selection() -> None:
    game = OngoingGame(
        "jgWZLWs6",
        "jgWZLWs6abcd",
        "white",
        "unused",
        "Stockfish level 1",
        True,
    )

    assert _ongoing_game_label(game) == (
        "Stockfish level 1 - playing White, your turn - jgWZLWs6"
    )


def test_lichess_board_state_uses_remote_fen_and_last_move() -> None:
    game = LegalGame()
    result = game.apply_move((6, 4), (4, 4))
    state = LichessGameState(
        ("e2e4",),
        result.fen,
        "black",
        0,
        0,
        0,
        0,
        "started",
        None,
        "*",
    )

    position, last_move = _lichess_board_state(state)

    assert (6, 4) not in position
    assert position[(4, 4)] == "P"
    assert last_move == ((6, 4), (4, 4))


def test_lichess_resync_adopts_browser_move_and_reply_without_submitting() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np

    from src.chess_camera.chess_position import PiecePositionSynchronizer
    from src.chess_camera.lichess_game_controller import LichessGameController
    from src.chess_camera.occupancy import OccupancyResult, OccupancyUpdate

    before = LegalGame()
    after = LegalGame()
    after.apply_move((6, 1), (5, 1))
    after.apply_move((1, 7), (3, 7))
    state = LichessGameState(
        ("b2b3", "h7h5"), after.fen, "white", 90_000, 240_000,
        0, 0, "started", None, "*",
    )
    game = LichessGameFull(
        "resync1", before.fen,
        LichessPlayer("white", "Local", None),
        LichessPlayer("black", "Remote", None), state,
    )
    synchronizer = PiecePositionSynchronizer()
    synchronizer.restore(before.position)
    frame, grid = object(), object()
    window = MagicMock()
    window._latest_frame = frame
    window._calibration_result.mapping.camera_grid = grid
    window._piece_side_orientation_needs_detection = False
    window._board_quarter_turns = 0
    window._lichess_player_color = "white"
    window._lichess_opponent_name = "Remote"
    window._lichess_game_id = game.game_id
    window._latest_lichess_game = game
    window._lichess_disconnect_requested = False
    window._lichess_resync_game_id = None
    window._camera_geometry_ready = True
    window._calibrator.active = False
    window._exclusive_board_diagnostic_active = False
    window._board_orientation_needs_detection = False
    window._lichess_submission_thread = None
    window._pending_lichess_local_move = None
    window._pending_promotion_selection = None
    window._reset_to_start_requested = False
    window._piece_synchronizer = synchronizer
    window._game_mode = "offline-game"
    window._offline_turn_inference_pending = False
    window._reconciliation_blackout_generation = 0
    window._complete_physical_reconciliation.side_effect = (
        lambda *args: CameraWindow._complete_physical_reconciliation(window, *args)
    )
    window._lichess_game_controller = LichessGameController(
        game.game_id, before.fen, "black", "Remote",
    )
    window._lichess_player_color = "black"
    window._lichess_game_controller.accept_server_history(("b2b3",))
    window._lichess_resync_target.side_effect = lambda: CameraWindow._lichess_resync_target(window)
    window._begin_lichess_resync.side_effect = (
        lambda *args: CameraWindow._begin_lichess_resync(window, *args)
    )
    window._start_automatic_lichess_reconciliation.side_effect = (
        lambda: CameraWindow._start_automatic_lichess_reconciliation(window)
    )
    CameraWindow._update_occupancy(window)
    window._begin_lichess_resync.assert_not_called()

    window._lichess_player_color = "white"
    window._lichess_game_controller = LichessGameController(
        game.game_id, before.fen, "white", "Remote",
    )
    window._lichess_game_controller.accept_server_history(state.moves)
    window._pending_promotion_selection = object()
    CameraWindow._update_occupancy(window)
    assert window._lichess_resync_game_id is None
    window._pending_promotion_selection = None
    CameraWindow._update_occupancy(window)
    assert window._lichess_resync_game_id == game.game_id
    assert window._lichess_resync_last_frame is frame
    window._begin_physical_reconciliation.assert_not_called()
    detector = window._occupancy_detector
    detector.model = SimpleNamespace(
        occupancy_threshold=0.5, occupancy_uncertainty=0.1, colour_confidence_threshold=0.8,
    )

    def verify(position, *, unknown=None, wrong_colour=None):
        scores = np.full((8, 8), 0.05)
        white = np.full((8, 8), 0.5)
        labels = np.full((8, 8), "empty", dtype="<U8")
        for square, piece in position.items():
            labels[square] = "occupied"
            scores[square] = 0.95
            white[square] = 0.95 if piece.isupper() else 0.05
        if unknown is not None:
            labels[unknown] = "unknown"
            scores[unknown] = 0.5
        if wrong_colour is not None:
            white[wrong_colour] = 1.0 - white[wrong_colour]
        detector.latest = SimpleNamespace(occupancy=scores, white=white)
        CameraWindow._verify_lichess_resync(
            window, game, OccupancyUpdate("stable", 3, 3, OccupancyResult(labels, scores)),
        )

    verify(before.position)
    assert set(window._board_widget.set_reconciliation_squares.call_args.args[0]) == {
        (6, 1), (5, 1), (1, 7), (3, 7),
    }
    verify(after.position, unknown=(4, 4))
    verify(after.position, wrong_colour=(5, 1))
    window._reference_move_tracker.set_reference.assert_not_called()
    assert synchronizer.position == before.position

    verify(after.position)

    assert synchronizer.position == after.position
    assert window._lichess_game_controller.physical_fen == state.fen
    assert window._lichess_game_controller.server_moves == state.moves
    assert not window._lichess_game_controller.pending_moves
    assert window._lichess_resync_game_id is None
    window._reference_move_tracker.set_reference.assert_called_once_with(frame, grid, 0)
    window._begin_lichess_local_move_submission.assert_not_called()
    window._update_projected_lichess_clocks.assert_not_called()


def test_lichess_board_update_keeps_reconciliation_target_current() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    original = LichessGameState(
        (),
        LegalGame().fen,
        "white",
        0,
        0,
        0,
        0,
        "started",
        None,
        "*",
    )
    legal_game = LegalGame()
    moved = legal_game.apply_move((6, 4), (4, 4))
    current = LichessGameState(
        ("e2e4",),
        moved.fen,
        "black",
        0,
        0,
        0,
        0,
        "started",
        None,
        "*",
    )
    full = LichessGameFull(
        "game1234",
        "startpos",
        LichessPlayer("white", "Local", 1500),
        LichessPlayer("black", "Remote", 1500),
        original,
    )
    window = SimpleNamespace(
        _latest_lichess_state=None,
        _latest_lichess_game=full,
        _lichess_game_id=full.game_id,
        _lichess_board_widget=MagicMock(),
        _update_turn_indicator=MagicMock(),
    )

    CameraWindow._update_lichess_board(window, current)

    assert window._latest_lichess_game.state == current


def test_turn_indicator_tracks_authoritative_side_to_move() -> None:
    game = LegalGame()

    assert _turn_indicator_state("offline-game", game) == (
        "#ffffff",
        "White to move",
    )

    game.apply_move((6, 4), (4, 4))

    assert _turn_indicator_state("offline-game", game) == (
        "#000000",
        "Black to move",
    )


def test_turn_indicator_is_hidden_while_offline_turn_is_unknown() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    indicator = MagicMock()
    turn_text = MagicMock()
    window = SimpleNamespace(
        _latest_lichess_state=None,
        _offline_turn_inference_pending=True,
        _game_mode="offline-game",
        _legal_game=LegalGame(),
        _turn_indicator=indicator,
        _turn_text=turn_text,
        _update_projected_turn_indicator=MagicMock(),
    )

    CameraWindow._update_turn_indicator(window)

    indicator.hide.assert_called_once_with()
    indicator.show.assert_not_called()
    turn_text.setText.assert_called_once_with("Not enforced")
    window._update_projected_turn_indicator.assert_called_once_with()


def test_turn_indicator_reports_completed_game() -> None:
    game = LegalGame()
    for source, destination in (
        ((6, 5), (5, 5)),
        ((1, 4), (3, 4)),
        ((6, 6), (4, 6)),
        ((0, 3), (4, 7)),
    ):
        game.apply_move(source, destination)

    assert _turn_indicator_state("offline-game", game) == (
        "#808080",
        "Game over: 0-1",
    )


def test_offline_checkmate_projects_result_without_clocks() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    game = LegalGame()
    for source, destination in (
        ((6, 5), (5, 5)),
        ((1, 4), (3, 4)),
        ((6, 6), (4, 6)),
        ((0, 3), (4, 7)),
    ):
        game.apply_move(source, destination)
    window = SimpleNamespace(
        _project_turn_indicator=True,
        _game_mode="offline-game",
        _legal_game=game,
        _latest_lichess_state=None,
        _board_quarter_turns=3,
        _projector_window=MagicMock(),
    )

    CameraWindow._update_projected_turn_indicator(window)

    window._projector_window.set_turn_indicator.assert_called_once_with(
        None, board_quarter_turns=3,
    )
    window._projector_window.set_edge_clocks.assert_called_once_with(
        None,
        None,
        board_quarter_turns=3,
        result="0-1",
    )


def test_first_offline_move_starts_next_players_clock() -> None:
    from types import SimpleNamespace

    now = [0.0]
    clock = OfflineClock(600_000, 5_000, clock=lambda: now[0])
    game = LegalGame()
    game.apply_move((6, 4), (4, 4))
    window = SimpleNamespace(
        _offline_clock_enabled=True,
        _offline_clock=clock,
        _legal_game=game,
        _offline_undo_game=None,
        _offline_undo_clocks=[],
        _persist_offline_clock=lambda: None,
    )

    CameraWindow._offline_clock_move_accepted(window)

    snapshot = clock.snapshot()
    assert snapshot.active_player == "black"
    assert snapshot.running is True
    assert snapshot.white_time_ms == 605_000
    assert snapshot.black_time_ms == 605_000


def test_offline_clock_timeout_projects_result_and_expired_player() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    now = [0.0]
    clock = OfflineClock(1_000, 0, clock=lambda: now[0])
    clock.start("white")
    now[0] = 1.0
    window = SimpleNamespace(
        _offline_clock_panel=MagicMock(),
        _offline_clock_enabled=True,
        _game_mode="offline-game",
        _latest_lichess_state=None,
        _offline_clock=clock,
        _offline_white_clock=MagicMock(),
        _offline_black_clock=MagicMock(),
        _offline_clock_status=MagicMock(),
        _offline_clock_button=MagicMock(),
        _offline_turn_inference_pending=False,
        _legal_game=LegalGame(),
        _projector_window=MagicMock(),
        _board_quarter_turns=2,
    )

    CameraWindow._refresh_offline_clock_display(window)

    window._offline_clock_status.setText.assert_called_once_with(
        "White flag fell"
    )
    window._projector_window.set_edge_clocks.assert_called_once_with(
        "00:00",
        "00:01",
        board_quarter_turns=2,
        result="0-1",
        expired_player="white",
        last_move=None,
        illegal_player=None,
    )

    game = window._legal_game
    game.apply_move((6, 4), (4, 4))
    CameraWindow._refresh_offline_clock_display(window)
    assert window._projector_window.set_edge_clocks.call_args.kwargs["last_move"] == (
        "white", "e2-e4",
    )
    game.apply_move((0, 6), (2, 5))
    CameraWindow._refresh_offline_clock_display(window)
    assert window._projector_window.set_edge_clocks.call_args.kwargs["last_move"] == (
        "black", "Ng8-f6",
    )
    game.rollback()
    CameraWindow._refresh_offline_clock_display(window)
    assert window._projector_window.set_edge_clocks.call_args.kwargs["last_move"] == (
        "white", "e2-e4",
    )
    game.reset()
    CameraWindow._refresh_offline_clock_display(window)
    assert window._projector_window.set_edge_clocks.call_args.kwargs["last_move"] is None


def test_illegal_correction_names_squares_legal_choices_and_turn() -> None:
    game = LegalGame()

    assert _illegal_correction_message(
        ((6, 4), (3, 4)),
        game,
    ) == (
        "Illegal physical move e2-e5 rejected. The physical piece is on e5; "
        "the accepted position requires it on e2. White to move. Move it "
        "from e5 back to e2, or directly to a legal destination: e4, e3."
    )
    assert _illegal_correction_message(
        ((1, 3), (3, 3)),
        game,
    ) == (
        "Illegal physical move d7-d5 rejected. The physical piece is on d5; "
        "the accepted position requires it on d7. White to move. This piece "
        "has no legal move now. Return it from d5 to d7, then make a White "
        "move."
    )
    assert _illegal_correction_message(
        ((4, 1), (4, 1)),
        game,
    ) == (
        "Illegal physical removal from b4 rejected. The accepted position "
        "requires the piece on b4. White to move. Return the piece to b4, "
        "then make a White move."
    )


def test_saved_offline_position_establishes_missing_move_reference() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    position = standard_position()
    frame = object()
    grid = object()
    tracker = SimpleNamespace(
        initialized=False,
        set_reference=MagicMock(),
    )
    window = SimpleNamespace(
        _game_mode="offline-game",
        _lichess_game_controller=None,
        _piece_synchronizer=SimpleNamespace(
            initialized=True,
            position=position,
        ),
        _reference_move_tracker=tracker,
        _latest_frame=frame,
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(camera_grid=grid),
        ),
        _board_quarter_turns=2,
        _persist_move_reference=MagicMock(),
        _occupancy_status=MagicMock(),
        _piece_status=MagicMock(),
        _board_widget=SimpleNamespace(
            set_occupied_squares=MagicMock(),
        ),
    )

    handled = CameraWindow._ensure_offline_move_reference(
        window,
        frozenset(position),
    )

    assert handled
    tracker.set_reference.assert_called_once_with(frame, grid, 2)
    window._persist_move_reference.assert_called_once_with()
    window._board_widget.set_occupied_squares.assert_called_once_with(
        frozenset(position)
    )


def test_saved_offline_position_mismatch_keeps_tracking_paused() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    position = standard_position()
    observed = frozenset((set(position) - {(6, 4)}) | {(4, 4)})
    tracker = SimpleNamespace(
        initialized=False,
        set_reference=MagicMock(),
    )
    window = SimpleNamespace(
        _game_mode="offline-game",
        _lichess_game_controller=None,
        _piece_synchronizer=SimpleNamespace(
            initialized=True,
            position=position,
        ),
        _reference_move_tracker=tracker,
        _latest_frame=object(),
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(camera_grid=object()),
        ),
        _board_quarter_turns=0,
        _persist_move_reference=MagicMock(),
        _occupancy_status=MagicMock(),
        _piece_status=MagicMock(),
        _board_widget=MagicMock(),
    )

    handled = CameraWindow._ensure_offline_move_reference(window, observed)

    assert handled
    tracker.set_reference.assert_not_called()
    window._persist_move_reference.assert_not_called()
    assert "e4, e2" in window._piece_status.setText.call_args.args[0]


def test_illegal_relocation_projects_source_and_destination_red() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    move = ((6, 1), (4, 1))
    tracker = MagicMock()
    tracker.observe.return_value = ReferenceTrackerUpdate(
        "illegal-relocation",
        move,
        "Illegal relocation b2-b4.",
    )
    tracker.rejected_move_is_restored.return_value = False
    window = SimpleNamespace(
        _latest_frame=object(),
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(camera_grid=object())
        ),
        _pending_lichess_local_move=None,
        _lichess_game_controller=None,
        _piece_synchronizer=SimpleNamespace(position={}),
        _legal_game=LegalGame(
            "rnbqkbnr/p3pppp/2p5/1p3P2/2PpP3/3P4/PP4PP/"
            "RNBQKBNR b KQkq - 0 1"
        ),
        _game_mode="offline-game",
        _reference_move_tracker=tracker,
        _board_quarter_turns=0,
        _occupancy_status=MagicMock(),
        _last_runtime_tracker_state="watching",
        _record_runtime_diagnostic=MagicMock(),
        _restore_pending_lichess_guidance_after_no_change=MagicMock(),
        _last_rejected_move=None,
        _board_widget=SimpleNamespace(
            set_illegal_source=MagicMock(),
        ),
        _piece_status=MagicMock(),
        _project_illegal_move_correction=MagicMock(),
    )

    CameraWindow._update_reference_move_tracking(window)

    window._board_widget.set_illegal_source.assert_called_once_with(move[0])
    window._project_illegal_move_correction.assert_called_once_with(move)
    assert window._last_rejected_move == move
    assert CameraWindow._projected_illegal_move_player(window) == "black"
    window._last_rejected_move = None
    assert CameraWindow._projected_illegal_move_player(window) is None


@pytest.mark.parametrize("operator_confirmed", [False, True])
def test_illegal_board_change_marks_all_squares_and_requires_full_restoration(
    operator_confirmed: bool,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np

    from src.chess_camera.occupancy import OccupancyResult, OccupancyUpdate

    game = LegalGame("3k3r/8/8/8/8/8/8/4K3 b - - 0 1")
    changed = ((0, 2), (0, 3), (0, 5), (0, 7))
    tracker = MagicMock()
    tracker.observe.return_value = ReferenceTrackerUpdate(
        "illegal-board-change", None, "Illegal board change.", correction_squares=changed,
    )
    window = SimpleNamespace(
        _latest_frame=object(),
        _calibration_result=SimpleNamespace(mapping=SimpleNamespace(camera_grid=object())),
        _pending_lichess_local_move=None,
        _lichess_game_controller=None,
        _piece_synchronizer=SimpleNamespace(position=game.position, restore=MagicMock()),
        _legal_game=game,
        _game_mode="offline-game",
        _reference_move_tracker=tracker,
        _board_quarter_turns=0,
        _occupancy_status=MagicMock(),
        _last_runtime_tracker_state="watching",
        _record_runtime_diagnostic=MagicMock(),
        _restore_pending_lichess_guidance_after_no_change=MagicMock(),
        _last_rejected_move=None,
        _board_widget=MagicMock(),
        _piece_status=MagicMock(),
        _project_illegal_correction_squares=MagicMock(),
        _resume_board_edge_activity_indicator=MagicMock(),
        _illegal_correction_generation=1,
        _persist_move_reference=MagicMock(),
        _persist_piece_position=MagicMock(),
        _persist_game_state=MagicMock(),
        _piece_side_orientation_needs_detection=False,
        _occupancy_detector=SimpleNamespace(
            model=SimpleNamespace(occupancy_threshold=0.5, occupancy_uncertainty=0.05),
        ),
    )
    CameraWindow._update_reference_move_tracking(window)

    window._board_widget.set_reconciliation_squares.assert_called_once_with(changed)
    window._project_illegal_correction_squares.assert_called_once_with(
        changed, vacated_squares=((0, 3), (0, 7)),
    )
    assert CameraWindow._projected_illegal_move_player(window) == "black"

    incomplete = frozenset({(0, 3), (0, 5), (7, 4)})
    tracker.observe.return_value = ReferenceTrackerUpdate(
        "accepted", ((0, 7), (0, 5)), "Candidate after partial correction.",
    )
    CameraWindow._update_reference_move_tracking(window, incomplete)
    tracker.commit_accepted.assert_not_called()
    assert CameraWindow._projected_illegal_move_player(window) == "black"

    window._project_illegal_correction_squares.reset_mock()
    tracker.observe.return_value = ReferenceTrackerUpdate(
        "ambiguous", None, "Restored occupancy, different appearance.",
        np.full((8, 8), 0.1, dtype=np.float32),
    )
    CameraWindow._update_reference_move_tracking(
        window, frozenset(game.position), complete_occupancy=True,
    )
    window._project_illegal_correction_squares.assert_not_called()
    tracker.set_reference.assert_not_called()
    assert window._board_widget.set_reconciliation_squares.call_args.args == ((),)
    assert "Confirm physical board matches" in window._piece_status.setText.call_args.args[0]
    assert CameraWindow._projected_illegal_move_player(window) is None

    if operator_confirmed:
        labels = np.full((8, 8), "empty", dtype="<U8")
        for square in game.position:
            labels[square] = "occupied"
        scores = np.where(labels == "occupied", 0.99, 0.01).astype(np.float32)
        uncertain = scores.copy()
        uncertain[0, 7] = 0.5
        window._offline_resync_confirmation = game.fen, 0
        CameraWindow._apply_offline_board_confirmation(
            window, OccupancyUpdate("stable", 3, 3, OccupancyResult(labels, uncertain)),
        )
        tracker.set_reference.assert_not_called()
        assert window._offline_resync_confirmation is None
        window._offline_resync_confirmation = game.fen, 0
        CameraWindow._apply_offline_board_confirmation(
            window, OccupancyUpdate("stable", 3, 3, OccupancyResult(labels, scores)),
        )
    else:
        CameraWindow._update_reference_move_tracking(window, incomplete, complete_occupancy=True)
        assert CameraWindow._projected_illegal_move_player(window) == "black"
        window._project_illegal_correction_squares.assert_called_once()
        tracker.observe.return_value = ReferenceTrackerUpdate("watching", None, "Board restored.")
        CameraWindow._update_reference_move_tracking(window)
        tracker.set_reference.assert_not_called()
        CameraWindow._update_reference_move_tracking(window, frozenset(game.position))

    tracker.set_reference.assert_called_once()
    tracker.commit_accepted.assert_not_called()
    assert not window._illegal_board_change_squares
    assert window._board_widget.set_reconciliation_squares.call_args.args == ((),)
    assert CameraWindow._projected_illegal_move_player(window) is None
    assert game.status.turn == "black"


def test_offline_legal_move_replaces_multi_piece_correction_only_with_full_evidence() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np

    from src.chess_camera.chess_position import PiecePositionSynchronizer

    game = LegalGame()
    game.apply_move((7, 6), (5, 5))
    before = game.fen
    synchronizer = PiecePositionSynchronizer()
    synchronizer.restore(game.position)
    move = ((1, 3), (3, 3))  # d7-d5 after Nf3
    projected = ((0, 2), (0, 3), (4, 2), (4, 3))  # c8, d8, c4, d4
    after = LegalGame(before).apply_move(*move).position
    tracker = MagicMock()
    tracker.observe.return_value = ReferenceTrackerUpdate(
        "accepted", move, "Accepted d7-d5.", np.zeros((8, 8), dtype=np.float32),
    )
    window = SimpleNamespace(
        _latest_frame=object(),
        _calibration_result=SimpleNamespace(mapping=SimpleNamespace(camera_grid=object())),
        _pending_lichess_local_move=None,
        _lichess_game_controller=None,
        _piece_synchronizer=synchronizer,
        _legal_game=game,
        _game_mode="offline-game",
        _reference_move_tracker=tracker,
        _board_quarter_turns=0,
        _promotion_mode="auto-queen",
        _occupancy_status=MagicMock(),
        _last_runtime_tracker_state="ambiguous",
        _record_runtime_diagnostic=MagicMock(),
        _restore_pending_lichess_guidance_after_no_change=MagicMock(),
        _last_rejected_move=None,
        _illegal_board_change_squares=projected,
        _illegal_board_change_needs_confirmation=True,
        _illegal_move_clock_player="black",
        _board_widget=MagicMock(),
        _piece_status=MagicMock(),
        _project_illegal_correction_squares=MagicMock(),
        _persist_piece_position=MagicMock(),
        _persist_move_reference=MagicMock(),
        _persist_game_state=MagicMock(),
        _offline_clock_move_accepted=MagicMock(),
        _update_turn_indicator=MagicMock(),
        _project_offline_accepted_move=MagicMock(),
    )

    expected_occupied = frozenset(after)
    CameraWindow._update_reference_move_tracking(window, expected_occupied)
    CameraWindow._update_reference_move_tracking(
        window, expected_occupied - {projected[0]} | {projected[2]}, complete_occupancy=True,
    )

    assert game.fen == before
    assert window._illegal_board_change_squares == projected
    assert "not accepted" in window._occupancy_status.setText.call_args.args[0]
    tracker.commit_accepted.assert_not_called()
    window._offline_clock_move_accepted.assert_not_called()
    window._project_illegal_correction_squares.assert_called_once()

    call_order: list[str] = []
    window._board_widget.set_occupied_squares.side_effect = (
        lambda _: call_order.append("ui")
    )
    window._project_offline_accepted_move.side_effect = (
        lambda _: call_order.append("project")
    )
    window._persist_piece_position.side_effect = (
        lambda _: call_order.append("persist-position")
    )
    window._persist_move_reference.side_effect = (
        lambda: call_order.append("persist-reference")
    )
    window._persist_game_state.side_effect = (
        lambda: call_order.append("persist-game")
    )
    CameraWindow._update_reference_move_tracking(window, expected_occupied, complete_occupancy=True)

    assert game.position == synchronizer.position == after
    assert game.status.turn == "white"
    assert not window._illegal_board_change_squares
    assert CameraWindow._projected_illegal_move_player(window) is None
    assert window._board_widget.set_reconciliation_squares.call_args.args == ((),)
    tracker.commit_accepted.assert_called_once_with(move)
    window._offline_clock_move_accepted.assert_called_once_with()
    window._project_offline_accepted_move.assert_called_once_with(move)
    assert call_order == [
        "ui",
        "project",
        "persist-position",
        "persist-reference",
        "persist-game",
    ]


def test_lichess_illegal_move_label_only_applies_to_local_turn() -> None:
    controller = LichessGameController("game1234", "startpos", "white", "Opponent")
    controller.accept_server_history(())
    illegal = ((6, 4), (3, 4))
    legal = ((6, 4), (4, 4))

    assert CameraWindow._illegal_lichess_move_player(controller, illegal) == "white"
    assert CameraWindow._illegal_lichess_move_player(controller, legal) is None

    controller.accept_server_history(("e2e4", "e7e5"))
    assert CameraWindow._illegal_lichess_move_player(controller, illegal) is None


def test_first_accepted_black_move_determines_offline_turn() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.chess_camera.chess_position import PiecePositionSynchronizer

    position = LegalGame().position
    position.pop((6, 0))
    synchronizer = PiecePositionSynchronizer()
    synchronizer.restore(position)
    move = ((1, 0), (2, 0))
    tracker = MagicMock()
    tracker.observe.return_value = ReferenceTrackerUpdate(
        "accepted",
        move,
        "Accepted a7-a6.",
    )
    tracker.rejected_move_is_restored.return_value = False
    window = SimpleNamespace(
        _latest_frame=object(),
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(camera_grid=object())
        ),
        _pending_lichess_local_move=None,
        _lichess_game_controller=None,
        _piece_synchronizer=synchronizer,
        _legal_game=_inferred_offline_game_for_source(position, (7, 4)),
        _game_mode="offline-game",
        _offline_turn_inference_pending=True,
        _pending_offline_games=None,
        _reference_move_tracker=tracker,
        _board_quarter_turns=0,
        _occupancy_status=MagicMock(),
        _last_runtime_tracker_state="watching",
        _record_runtime_diagnostic=MagicMock(),
        _restore_pending_lichess_guidance_after_no_change=MagicMock(),
        _last_rejected_move=None,
        _illegal_correction_last_projected_move=None,
        _board_widget=MagicMock(),
        _piece_status=MagicMock(),
        _project_illegal_move_correction=MagicMock(),
        _promotion_mode="auto-queen",
        _persist_piece_position=MagicMock(),
        _persist_move_reference=MagicMock(),
        _persist_game_state=MagicMock(),
        _update_turn_indicator=MagicMock(),
        _project_offline_accepted_move=MagicMock(),
    )

    CameraWindow._update_reference_move_tracking(window)

    observed_signatures = tracker.observe.call_args.args[4]
    observed_uci = {signature.uci for signature in observed_signatures}
    assert "e2e4" in observed_uci
    assert "e7e5" in observed_uci
    assert window._offline_turn_inference_pending is False
    assert window._pending_offline_games is None
    assert window._legal_game.status.turn == "white"
    assert synchronizer.position[(2, 0)] == "p"
    window._persist_game_state.assert_called_once_with()
    window._project_offline_accepted_move.assert_called_once_with(move)


@pytest.mark.parametrize(
    "promotion_mode",
    ["auto-queen", "select-promoted-piece"],
)
def test_pending_opponent_move_offers_compound_replies_to_tracker(
    promotion_mode: str,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    controller = LichessGameController(
        "game1234",
        "startpos",
        "black",
        "Opponent",
    )
    controller.accept_server_history(())
    controller.accept_server_history(("e2e4",))
    candidate = next(
        item
        for item in controller.compound_move_candidates
        if item.reply_signature.uci == "e7e5"
    )
    tracker = MagicMock()
    tracker.observe.return_value = ReferenceTrackerUpdate(
        "compound-accepted",
        (
            candidate.reply_signature.source,
            candidate.reply_signature.destination,
        ),
        "Compound reply accepted.",
        compound_uci="e7e5",
    )
    begin_submission = MagicMock()
    window = SimpleNamespace(
        _latest_frame=object(),
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(camera_grid=object())
        ),
        _pending_lichess_local_move=None,
        _lichess_game_controller=controller,
        _piece_synchronizer=SimpleNamespace(
            position=controller.physical_position
        ),
        _legal_game=LegalGame(),
        _game_mode="diagnostic",
        _promotion_mode=promotion_mode,
        _reference_move_tracker=tracker,
        _board_quarter_turns=0,
        _occupancy_status=MagicMock(),
        _last_runtime_tracker_state="watching",
        _record_runtime_diagnostic=MagicMock(),
        _restore_pending_lichess_guidance_after_no_change=MagicMock(),
        _last_rejected_move=None,
        _illegal_correction_last_projected_move=None,
        _board_widget=MagicMock(),
        _piece_status=MagicMock(),
        _lichess_sync_status=MagicMock(),
        _begin_lichess_local_move_submission=begin_submission,
    )

    CameraWindow._update_reference_move_tracking(window)

    assert (
        candidate.verification_signature
        in tracker.observe.call_args.kwargs["compound_signatures"]
    )
    begin_submission.assert_called_once_with(
        (
            candidate.reply_signature.source,
            candidate.reply_signature.destination,
        ),
        "e7e5",
        candidate.final_result,
        compound_candidate=candidate,
    )


def test_compound_correction_commits_only_proven_opponent_move() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.chess_camera.chess_position import PiecePositionSynchronizer

    controller = LichessGameController(
        "game1234",
        "startpos",
        "white",
        "Opponent",
        physical_fen=(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/"
            "RNBQKBNR b KQkq - 0 1"
        ),
    )
    controller.accept_server_history(("e2e4",))
    controller.accept_server_history(("e2e4", "e7e5"))
    expected = controller.expected_signature
    opponent_result = controller.pending_result
    assert expected is not None
    assert opponent_result is not None
    wrong_reply = ((6, 5), (3, 5))
    correction_squares = wrong_reply
    tracker = MagicMock()
    tracker.observe.return_value = ReferenceTrackerUpdate(
        "compound-correction",
        None,
        "Opponent move verified; undo the incorrect local reply.",
        correction_moves=(
            (expected.source, expected.destination),
            wrong_reply,
        ),
        correction_squares=correction_squares,
        opponent_move_proven=True,
    )
    tracker.rejected_move_is_restored.return_value = False
    synchronizer = PiecePositionSynchronizer()
    synchronizer.restore(controller.physical_position)
    board_widget = MagicMock()
    window = SimpleNamespace(
        _latest_frame=object(),
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(camera_grid=object())
        ),
        _pending_lichess_local_move=None,
        _lichess_game_controller=controller,
        _piece_synchronizer=synchronizer,
        _legal_game=LegalGame(),
        _game_mode="diagnostic",
        _promotion_mode="auto-queen",
        _reference_move_tracker=tracker,
        _board_quarter_turns=0,
        _occupancy_status=MagicMock(),
        _last_runtime_tracker_state="watching",
        _record_runtime_diagnostic=MagicMock(),
        _restore_pending_lichess_guidance_after_no_change=MagicMock(),
        _last_rejected_move=None,
        _illegal_correction_last_projected_move=None,
        _board_widget=board_widget,
        _piece_status=MagicMock(),
        _lichess_sync_status=MagicMock(),
        _last_projected_lichess_uci=expected.uci,
        _persist_piece_position=MagicMock(),
        _project_illegal_correction_squares=MagicMock(),
    )

    CameraWindow._update_reference_move_tracking(window)

    assert controller.pending_moves == ()
    assert controller.physical_position == opponent_result.position
    assert synchronizer.position == opponent_result.position
    tracker.commit_accepted.assert_not_called()
    board_widget.set_reconciliation_squares.assert_called_once_with(
        correction_squares
    )
    window._project_illegal_correction_squares.assert_called_once_with(
        correction_squares
    )


def test_compound_correction_commits_neither_when_opponent_move_is_wrong() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    controller = LichessGameController(
        "game1234",
        "startpos",
        "white",
        "Opponent",
        physical_fen=(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/"
            "RNBQKBNR b KQkq - 0 1"
        ),
    )
    controller.accept_server_history(("e2e4",))
    controller.accept_server_history(("e2e4", "e7e5"))
    original_position = controller.physical_position
    moves = (((1, 4), (2, 4)), ((6, 5), (5, 5)))
    correction_squares = tuple(
        square for move in moves for square in move
    )
    tracker = MagicMock()
    tracker.observe.return_value = ReferenceTrackerUpdate(
        "compound-correction",
        None,
        "Opponent move is incorrect; restore both relocations.",
        correction_moves=moves,
        correction_squares=correction_squares,
        opponent_move_proven=False,
    )
    tracker.rejected_move_is_restored.return_value = False
    board_widget = MagicMock()
    window = SimpleNamespace(
        _latest_frame=object(),
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(camera_grid=object())
        ),
        _pending_lichess_local_move=None,
        _lichess_game_controller=controller,
        _piece_synchronizer=SimpleNamespace(position=original_position),
        _legal_game=LegalGame(),
        _game_mode="diagnostic",
        _promotion_mode="auto-queen",
        _reference_move_tracker=tracker,
        _board_quarter_turns=0,
        _occupancy_status=MagicMock(),
        _last_runtime_tracker_state="watching",
        _record_runtime_diagnostic=MagicMock(),
        _restore_pending_lichess_guidance_after_no_change=MagicMock(),
        _last_rejected_move=None,
        _illegal_correction_last_projected_move=None,
        _board_widget=board_widget,
        _piece_status=MagicMock(),
        _lichess_sync_status=MagicMock(),
        _project_illegal_correction_squares=MagicMock(),
    )

    CameraWindow._update_reference_move_tracking(window)

    assert controller.pending_moves == ("e7e5",)
    assert controller.physical_position == original_position
    tracker.commit_accepted.assert_not_called()
    board_widget.set_reconciliation_squares.assert_called_once_with(
        correction_squares
    )
    window._project_illegal_correction_squares.assert_called_once_with(
        correction_squares
    )


def test_compound_correction_restoration_commits_new_reference() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    tracker = MagicMock()
    tracker.observe.return_value = ReferenceTrackerUpdate(
        "compound-correction-restored",
        ((1, 4), (3, 4)),
        "Opponent-only position verified.",
        opponent_move_proven=True,
    )
    tracker.rejected_move_is_restored.return_value = False
    board_widget = MagicMock()
    window = SimpleNamespace(
        _latest_frame=object(),
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(camera_grid=object())
        ),
        _pending_lichess_local_move=None,
        _lichess_game_controller=MagicMock(expected_signature=None),
        _piece_synchronizer=SimpleNamespace(position={}),
        _legal_game=LegalGame(),
        _game_mode="diagnostic",
        _promotion_mode="auto-queen",
        _reference_move_tracker=tracker,
        _board_quarter_turns=0,
        _occupancy_status=MagicMock(),
        _last_runtime_tracker_state="compound-correction",
        _record_runtime_diagnostic=MagicMock(),
        _restore_pending_lichess_guidance_after_no_change=MagicMock(),
        _last_rejected_move=((6, 5), (3, 5)),
        _illegal_correction_last_projected_move=((6, 5), (3, 5)),
        _board_widget=board_widget,
        _piece_status=MagicMock(),
        _lichess_sync_status=MagicMock(),
        _persist_move_reference=MagicMock(),
        _resume_board_edge_activity_indicator=MagicMock(),
    )

    CameraWindow._update_reference_move_tracking(window)

    tracker.commit_compound_correction_reference.assert_called_once_with()
    window._persist_move_reference.assert_called_once_with()
    board_widget.set_reconciliation_squares.assert_called_once_with(())
    assert window._last_rejected_move is None


def test_illegal_correction_restoration_refreshes_visual_reference() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np

    frame = object()
    grid = object()
    game = LegalGame()
    tracker = MagicMock()
    tracker.observe.return_value = ReferenceTrackerUpdate(
        "ambiguous",
        None,
        "Only a harmless placement residual remains.",
        np.zeros((8, 8), dtype=np.float32),
    )
    tracker.rejected_move_is_restored.return_value = True
    window = SimpleNamespace(
        _latest_frame=frame,
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(camera_grid=grid)
        ),
        _pending_lichess_local_move=None,
        _lichess_game_controller=None,
        _piece_synchronizer=SimpleNamespace(position=game.position),
        _legal_game=game,
        _game_mode="offline-game",
        _promotion_mode="auto-queen",
        _reference_move_tracker=tracker,
        _board_quarter_turns=0,
        _occupancy_status=MagicMock(),
        _last_runtime_tracker_state="ambiguous",
        _record_runtime_diagnostic=MagicMock(),
        _restore_pending_lichess_guidance_after_no_change=MagicMock(),
        _last_rejected_move=((3, 2), (4, 3)),
        _illegal_correction_last_projected_move=((3, 2), (4, 3)),
        _illegal_correction_generation=4,
        _board_widget=MagicMock(),
        _piece_status=MagicMock(),
        _lichess_sync_status=MagicMock(),
        _persist_move_reference=MagicMock(),
        _resume_board_edge_activity_indicator=MagicMock(),
    )

    CameraWindow._update_reference_move_tracking(window)

    tracker.set_reference.assert_called_once_with(frame, grid, 0)
    window._persist_move_reference.assert_called_once_with()
    assert window._last_rejected_move is None


def test_select_promotion_mode_excludes_only_compound_promotions() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    controller = LichessGameController(
        "game1234",
        "7k/P7/8/8/8/8/8/7K b - - 0 1",
        "white",
        "Opponent",
    )
    controller.accept_server_history(())
    controller.accept_server_history(("h8g8",))
    tracker = MagicMock()
    tracker.observe.return_value = ReferenceTrackerUpdate(
        "watching",
        None,
        "Watching.",
    )
    window = SimpleNamespace(
        _latest_frame=object(),
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(camera_grid=object())
        ),
        _pending_lichess_local_move=None,
        _lichess_game_controller=controller,
        _piece_synchronizer=SimpleNamespace(
            position=controller.physical_position
        ),
        _legal_game=LegalGame(),
        _game_mode="diagnostic",
        _promotion_mode="select-promoted-piece",
        _reference_move_tracker=tracker,
        _board_quarter_turns=0,
        _occupancy_status=MagicMock(),
        _last_runtime_tracker_state="watching",
        _record_runtime_diagnostic=MagicMock(),
        _restore_pending_lichess_guidance_after_no_change=MagicMock(),
        _last_rejected_move=None,
        _illegal_correction_last_projected_move=None,
        _board_widget=MagicMock(),
        _piece_status=MagicMock(),
        _lichess_sync_status=MagicMock(),
    )

    CameraWindow._update_reference_move_tracking(window)

    compound_signatures = tracker.observe.call_args.kwargs[
        "compound_signatures"
    ]
    compound_uci = {signature.uci for signature in compound_signatures}
    assert "h8g8+a7a8q" not in compound_uci
    assert any(uci.startswith("h8g8+h1") for uci in compound_uci)


def test_compound_submission_confirmation_commits_both_plies() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.chess_camera.chess_position import PiecePositionSynchronizer

    controller = LichessGameController(
        "game1234",
        "startpos",
        "black",
        "Opponent",
    )
    controller.accept_server_history(())
    controller.accept_server_history(("e2e4",))
    candidate = next(
        item
        for item in controller.compound_move_candidates
        if item.reply_signature.uci == "e7e5"
    )
    synchronizer = PiecePositionSynchronizer()
    synchronizer.restore(controller.physical_position)
    move = (
        candidate.reply_signature.source,
        candidate.reply_signature.destination,
    )
    telemetry = MagicMock()
    window = SimpleNamespace(
        _lichess_game_controller=controller,
        _pending_lichess_local_move=move,
        _pending_lichess_local_uci="e7e5",
        _pending_lichess_local_result=candidate.final_result,
        _pending_lichess_compound_candidate=candidate,
        _pending_lichess_telemetry_move_kind="ordinary",
        _pending_lichess_telemetry_accepted_at=12.5,
        _live_gameplay_telemetry=telemetry,
        _piece_synchronizer=synchronizer,
        _reference_move_tracker=MagicMock(),
        _lichess_worker=None,
        _board_widget=MagicMock(),
        _last_rejected_move=None,
        _persist_piece_position=MagicMock(),
        _persist_move_reference=MagicMock(),
        _latest_lichess_state=None,
        _piece_status=MagicMock(),
        _lichess_sync_status=MagicMock(),
        _record_runtime_diagnostic=MagicMock(),
        _project_accepted_move=MagicMock(),
    )
    window._clear_pending_lichess_local_move = (
        lambda: CameraWindow._clear_pending_lichess_local_move(window)
    )

    CameraWindow._lichess_local_move_accepted(
        window,
        "game1234",
        "e7e5",
    )

    assert controller.pending_moves == ()
    assert controller.server_moves == ("e2e4", "e7e5")
    assert synchronizer.position == candidate.final_result.position
    window._reference_move_tracker.commit_accepted.assert_called_once_with(
        move
    )
    window._project_accepted_move.assert_called_once_with(move)
    telemetry.accept.assert_called_once_with(
        "ordinary",
        at=12.5,
        uci="e7e5",
        san=candidate.final_result.san,
    )
    assert window._pending_lichess_compound_candidate is None


def test_rejected_compound_reply_leaves_opponent_move_pending() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    controller = LichessGameController(
        "game1234",
        "startpos",
        "black",
        "Opponent",
    )
    controller.accept_server_history(())
    controller.accept_server_history(("e2e4",))
    candidate = next(
        item
        for item in controller.compound_move_candidates
        if item.reply_signature.uci == "e7e5"
    )
    move = (
        candidate.reply_signature.source,
        candidate.reply_signature.destination,
    )
    telemetry = MagicMock()
    window = SimpleNamespace(
        _lichess_game_controller=controller,
        _pending_lichess_local_move=move,
        _pending_lichess_local_uci="e7e5",
        _pending_lichess_local_result=candidate.final_result,
        _pending_lichess_compound_candidate=candidate,
        _pending_lichess_telemetry_move_kind="ordinary",
        _pending_lichess_telemetry_accepted_at=12.5,
        _live_gameplay_telemetry=telemetry,
        _reference_move_tracker=MagicMock(),
        _last_rejected_move=None,
        _board_widget=MagicMock(),
        _piece_status=MagicMock(),
        _lichess_sync_status=MagicMock(),
        _record_runtime_diagnostic=MagicMock(),
        _project_illegal_move_correction=MagicMock(),
    )
    window._clear_pending_lichess_local_move = (
        lambda: CameraWindow._clear_pending_lichess_local_move(window)
    )

    CameraWindow._lichess_local_move_rejected(
        window,
        "game1234",
        "e7e5",
        "server rejected the move.",
    )

    assert controller.pending_moves == ("e2e4",)
    assert controller.physical_position == LegalGame().position
    window._reference_move_tracker.reset_activity.assert_called_once_with()
    window._project_illegal_move_correction.assert_called_once_with(move)
    telemetry.discard.assert_called_once_with(
        reason="lichess-submission-rejected",
        message="server rejected the move.",
    )
    assert window._pending_lichess_compound_candidate is None


def test_routine_tracker_transition_does_not_write_diagnostics() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    tracker = MagicMock()
    tracker.observe.return_value = ReferenceTrackerUpdate(
        "settling",
        None,
        "Board is clear; confirming a settled image.",
    )
    tracker.rejected_move_is_restored.return_value = False
    window = SimpleNamespace(
        _latest_frame=object(),
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(camera_grid=object())
        ),
        _pending_lichess_local_move=None,
        _lichess_game_controller=None,
        _piece_synchronizer=SimpleNamespace(position={}),
        _legal_game=LegalGame(),
        _game_mode="diagnostic",
        _reference_move_tracker=tracker,
        _board_quarter_turns=0,
        _occupancy_status=MagicMock(),
        _last_runtime_tracker_state="watching",
        _record_runtime_diagnostic=MagicMock(),
        _restore_pending_lichess_guidance_after_no_change=MagicMock(),
        _last_rejected_move=None,
    )

    CameraWindow._update_reference_move_tracking(window)

    assert window._last_runtime_tracker_state == "settling"
    window._record_runtime_diagnostic.assert_not_called()


def test_alignment_remap_waits_for_physical_move_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import MethodType, SimpleNamespace
    from unittest.mock import MagicMock

    scheduled_callbacks: list[object] = []
    monkeypatch.setattr(
        "src.chess_camera.camera_app.QTimer.singleShot",
        lambda _delay, callback: scheduled_callbacks.append(callback),
    )
    mapping = object()
    window = SimpleNamespace(
        _calibration_result=object(),
        _reference_move_tracker=SimpleNamespace(initialized=True),
        _pending_alignment_mapping=None,
        _pending_alignment_mapping_generation=0,
        _pending_alignment_mapping_verified=False,
        _verified_calibration_result=None,
        _projector_status=MagicMock(),
        _pending_lichess_local_move=None,
        _pending_promotion_selection=None,
        _last_rejected_move=None,
        _last_runtime_tracker_state="candidate",
        _apply_alignment_mapping_update=MagicMock(),
    )
    window._finish_pending_alignment_mapping = MethodType(
        CameraWindow._finish_pending_alignment_mapping,
        window,
    )
    window._alignment_mapping_conflicts_with_move_evaluation = MethodType(
        CameraWindow._alignment_mapping_conflicts_with_move_evaluation,
        window,
    )

    CameraWindow._alignment_mapping_updated(window, mapping, 4.7)

    assert window._pending_alignment_mapping == (mapping, 4.7)
    assert len(scheduled_callbacks) == 1

    CameraWindow._alignment_mapping_verified(window, mapping)
    assert window._pending_alignment_mapping_verified
    assert window._verified_calibration_result is None

    first_callback = scheduled_callbacks.pop()
    first_callback()

    window._apply_alignment_mapping_update.assert_not_called()
    assert len(scheduled_callbacks) == 1

    window._last_runtime_tracker_state = "watching"
    window._pending_lichess_local_move = ((6, 4), (4, 4))
    retry_callback = scheduled_callbacks.pop()
    retry_callback()

    window._apply_alignment_mapping_update.assert_not_called()
    assert len(scheduled_callbacks) == 1

    window._pending_lichess_local_move = None
    submission_finished_callback = scheduled_callbacks.pop()
    submission_finished_callback()

    window._apply_alignment_mapping_update.assert_called_once_with(
        mapping,
        4.7,
    )
    assert window._pending_alignment_mapping is None
    assert window._verified_calibration_result is window._calibration_result


def test_alignment_remap_applies_immediately_without_move_reference() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    mapping = object()
    apply_update = MagicMock()
    window = SimpleNamespace(
        _calibration_result=object(),
        _reference_move_tracker=SimpleNamespace(initialized=False),
        _apply_alignment_mapping_update=apply_update,
    )

    CameraWindow._alignment_mapping_updated(window, mapping, 8.0)

    apply_update.assert_called_once_with(mapping, 8.0)


def test_illegal_first_move_keeps_offline_turn_undetermined() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    move = ((1, 0), (4, 0))
    tracker = MagicMock()
    tracker.observe.return_value = ReferenceTrackerUpdate(
        "illegal-relocation",
        move,
        "Illegal relocation a7-a4.",
    )
    tracker.rejected_move_is_restored.return_value = False
    position = LegalGame().position
    window = SimpleNamespace(
        _latest_frame=object(),
        _calibration_result=SimpleNamespace(
            mapping=SimpleNamespace(camera_grid=object())
        ),
        _pending_lichess_local_move=None,
        _lichess_game_controller=None,
        _piece_synchronizer=SimpleNamespace(position=position),
        _legal_game=LegalGame(),
        _game_mode="offline-game",
        _offline_turn_inference_pending=True,
        _pending_offline_games=None,
        _reference_move_tracker=tracker,
        _board_quarter_turns=0,
        _occupancy_status=MagicMock(),
        _last_runtime_tracker_state="watching",
        _record_runtime_diagnostic=MagicMock(),
        _restore_pending_lichess_guidance_after_no_change=MagicMock(),
        _last_rejected_move=None,
        _board_widget=MagicMock(),
        _piece_status=MagicMock(),
        _project_illegal_move_correction=MagicMock(),
    )

    CameraWindow._update_reference_move_tracking(window)

    assert window._offline_turn_inference_pending is True
    assert "Black to move" in window._piece_status.setText.call_args.args[0]
    window._project_illegal_move_correction.assert_called_once_with(move)


def test_accepted_position_message_includes_authoritative_turn() -> None:
    game = LegalGame()

    assert _accepted_position_message(game) == (
        "Board matches the accepted position. White to move."
    )


def test_transient_tracking_phases_do_not_replace_visible_guidance() -> None:
    states: tuple[ReferenceTrackerState, ...] = (
        "activity",
        "settling",
        "candidate",
    )
    for state in states:
        assert (
            _reference_tracking_status_message(
                ReferenceTrackerUpdate(
                    state,
                    None,
                    "Internal phase detail.",
                )
            )
            is None
        )


def test_tracking_status_uses_stable_actionable_guidance() -> None:
    assert _reference_tracking_status_message(
        ReferenceTrackerUpdate(
            "waiting-for-clear",
            None,
            "Technical obstruction detail.",
        )
    ) == "Move your hand and other objects away from the board."
    assert _reference_tracking_status_message(
        ReferenceTrackerUpdate(
            "ambiguous",
            None,
            "Technical square scores.",
        )
    ) == (
        "Board change is unclear. Restore the accepted position, then move "
        "one piece at a time."
    )
    assert _reference_tracking_status_message(
        ReferenceTrackerUpdate(
            "pending-capture",
            None,
            "Captured piece removed from b4; complete the capture from a3.",
        )
    ) == "Captured piece removed from b4; complete the capture from a3."
