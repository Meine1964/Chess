import argparse
import json
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from math import ceil
from pathlib import Path
from time import monotonic, perf_counter
from typing import Literal, cast

import cv2
import numpy as np
from PySide6.QtCore import QByteArray, QSettings, QThread, QTimer, Qt, Signal
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QCloseEvent,
    QGuiApplication,
    QImage,
    QKeyEvent,
    QPixmap,
    QResizeEvent,
    QScreen,
)

from PySide6.QtMultimedia import (
    QCamera,
    QCameraDevice,
    QCameraFormat,
    QMediaCaptureSession,
    QMediaDevices,
    QVideoFrame,
    QVideoSink,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .board_detector import BoardDetection, BoardDetector, FloatArray, ImageArray
from .alignment_monitor import AlignmentMonitor
from .calibration_controller import (
    FAILURE_BOARD_NOT_VISIBLE,
    FAILURE_BOARD_OUTSIDE_PROJECTOR,
    FAILURE_CAMERA,
    FAILURE_CLEAR_PIECES,
    FAILURE_PROJECTOR_FOCUS,
    FAILURE_UNRELIABLE,
    CalibrationResult,
    ProjectorCalibrationController,
)
from .calibration_store import CalibrationStore
from .chess_position import (
    PieceCode,
    PiecePositionSynchronizer,
    Position,
    Square,
    position_fen_with_inferred_rights,
    square_name,
    standard_position,
    starting_occupied_squares,
)
from .chessboard_widget import ChessboardWidget, rotate_square
from .continuous_calibration import ContinuousCalibration
from .detection_timing import DetectionTimingMonitor
from .diagnostics import (
    DiagnosticStore,
    RawCameraCaptureService,
    RuntimeDiagnosticLog,
)
from .guidance_activity import (
    BlackoutSettlingDetector,
    BoardEdgeActivityDetector,
    board_edge_band_polygon,
    board_edge_camera_framing,
)
from .legal_game import (
    GameMode,
    LegalGame,
    LegalMoveResult,
    PromotionPiece,
    SanMove,
)
from .lichess_browser import LichessBrowserError, open_lichess_game
from .lichess_browser_clocks import BrowserClockReader, BrowserClocks
from .lichess_client import (
    AccountGameEvent,
    AiChallengeColor,
    LichessConfigurationError,
    LichessGameFull,
    LichessGameState,
    LichessPlayer,
    LichessPollingSnapshot,
    LichessReadOnlyClient,
    OngoingGame,
    PlayerColor,
)
from .lichess_game_controller import (
    CompoundMoveCandidate,
    LichessGameController,
)
from .lichess_worker import (
    LichessAiGameCreationWorker,
    LichessConnectionWorker,
    LichessGameAction,
    LichessGameActionWorker,
    LichessMoveSubmissionWorker,
)
from .occupancy import OccupancyResult, OccupancyUpdate, detect_starting_position_orientation
from .live_gameplay_telemetry import LiveGameplayTelemetry
from .move_conclusion_evidence import OfflineMoveConclusionEvidence
from .board_recognition import (
    BoardRecognitionDetector,
    BoardRecognitionModel,
    PieceColorLabel,
    load_playable_model,
)
from .board_model_library import BoardRun, FAMILIES, ROOT_SETTING, approval_key, approved_model, library_root, run_approval
from . import obstruction_model_library as obstruction_library
from .offline_clock import OfflineClock, OfflineClockSnapshot
from .obstruction_ai import (
    OBSTRUCTION_MAX_OBSERVATION_GAP_MS,
    ObstructionClearGate,
    ObstructionDetector,
    load_evaluated_obstruction_model,
)
from .whole_board_tools import (
    board_recipe_label,
    close_vision_tools,
    install_vision_tools,
    obstruction_recipe_label,
    vision_discontinuity,
    vision_move_accepted,
    vision_move_rejected,
    vision_submission,
)
from .projector import (
    MAX_CLOCK_OFFSET_PERCENT,
    CorrectionLabel,
    ProjectorWindow,
    board_focus_pattern,
    focus_pattern,
)
from .promotion_selection import (
    PROMOTION_CHOICES,
    ManipulationSettlingDetector,
    PromotionEdge,
    PromotionPolygons,
    observe_promotion_choices,
    promotion_choice_polygons,
    validate_promotion_polygons,
)
from .projector_calibration import (
    CalibrationError,
    MappingResult,
    bgr_to_gray,
    detect_board_orientation,
    square_polygons,
)
from .reconciliation import (
    LegalSuccessorMatch,
    compare_physical_occupancy,
    matching_legal_successors,
)
from .power_management import CameraAwakeInhibitor
from .reference_move_tracker import (
    ReferenceMoveTracker,
    ReferenceTrackerUpdate,
)
from .reference_store import ReferenceImageStore

_SETTINGS_ORGANIZATION = "ChessProject"
_SETTINGS_APPLICATION = "ChessboardCamera"
_CAMERA_SETTING = "camera/device_id"
_BOARD_MODEL_PATH_SETTING = "vision/active_board_model_path"
_BOARD_MODEL_DIGEST_SETTING = "vision/active_board_model_digest"
_BOARD_MODEL_APPROVAL_SETTING = "vision/active_board_model_family"
_OBSTRUCTION_MODEL_PATH_SETTING = "vision/active_obstruction_model_path"
_OBSTRUCTION_MODEL_APPROVAL_SETTING = "vision/active_obstruction_model_family"
_OBSTRUCTION_MODEL_DIGEST_SETTING = "vision/active_obstruction_model_digest"
_CAMERA_NAME_SETTING = "camera/device_name"
_PROJECTOR_SETTING = "projector/screen_name"
_PROJECTOR_LABEL_SETTING = "projector/screen_label"
_BOARD_ILLUMINATION_SETTING = "projector/board_illumination_percent"
_CLOCK_OFFSET_SETTING = "projector/clock_offset_percent"
_SHOW_PROJECTED_LAST_MOVE_SETTING = "projector/show_last_move"
_SAVE_DIAGNOSTICS_SETTING = "diagnostics/save_snapshots"
_LIVE_PREVIEW_SETTING = "camera/live_preview"
_LIVE_PREVIEW_INTERVAL_MILLISECONDS = 100
_RECONCILIATION_ENABLED = False
_LIVE_PREVIEW_OFF_TEXT = (
    "Live preview is off. Enable it with Camera > Show live preview."
)
_LICHESS_GAME_SETTING = "lichess/selected_game_id"
_PROMOTION_MODE_SETTING = "chess/promotion_mode"
_ALIGNMENT_REMAP_DELAY_MILLISECONDS = 750
_ALIGNMENT_REMAP_RETRY_MILLISECONDS = 250
_CALIBRATION_AGAIN = "then start Calibration > Full calibration again."
_NOT_CALIBRATED_STATUS = "Not calibrated. Waiting for automatic alignment."
_CALIBRATION_FAILURE_INSTRUCTIONS = {
    FAILURE_BOARD_NOT_VISIBLE: (
        "The board is not entirely within the camera view. Point the camera "
        "so the whole board, including its border, is visible and nothing "
        f"covers it, {_CALIBRATION_AGAIN}"
    ),
    FAILURE_CLEAR_PIECES: (
        "Too many pieces prevent the board lattice from being detected. "
        f"Remove all pieces from the board, {_CALIBRATION_AGAIN}"
    ),
    FAILURE_BOARD_OUTSIDE_PROJECTOR: (
        "The board is not entirely inside the projected image. Move the "
        "board or aim the projector so the projection covers the whole "
        f"board, {_CALIBRATION_AGAIN}"
    ),
    FAILURE_PROJECTOR_FOCUS: (
        "The projected stripes are too faint or blurred on the board. Focus "
        "the projector, keep shadows off the board, and dim strong room "
        f"light, {_CALIBRATION_AGAIN}"
    ),
    FAILURE_CAMERA: (
        "The camera stopped delivering fresh images. Check the camera "
        "connection and close other programs that use the camera, "
        f"{_CALIBRATION_AGAIN}"
    ),
    FAILURE_UNRELIABLE: (
        "The camera could not read the projected patterns reliably. Keep "
        "hands and moving objects away from the board, keep the camera and "
        "board still, and check that the projection is sharp, "
        f"{_CALIBRATION_AGAIN}"
    ),
}
_CALIBRATION_CLEAR_ACTION = (
    "Too many pieces hide the board. Clear the squares outlined in red in "
    f"the camera view, {_CALIBRATION_AGAIN}"
)
_CALIBRATION_CLEAR_MAP_ACTION = (
    "Too many pieces block the calibration. Green squares were usable; "
    f"remove the pieces from the red squares, {_CALIBRATION_AGAIN}"
)
_BOARD_EDGE_STUCK_DIAGNOSTIC_SECONDS = 3.0
_BOARD_EDGE_STUCK_REPEAT_SECONDS = 5.0
_OBSTRUCTION_BASELINE_RESET_SECONDS = 5
_GAMEPLAY_OCCUPANCY_REFRESH_STATES = frozenset(
    {"accepted", "compound-accepted"}
)
_GAMEPLAY_OCCUPANCY_FALLBACK_STATES = frozenset(
    {
        "ambiguous",
        "pending-capture",
        "pending-castling",
        "pending-en-passant",
        "waiting-for-clear",
    }
)
_GAMEPLAY_OCCUPANCY_CONFIRMATION_STATES = frozenset(
    {
        "settling",
        "candidate",
        "pending-capture",
        "pending-castling",
        "pending-en-passant",
    }
)
_GAMEPLAY_FRAME_INTERVAL_MILLISECONDS = 67
_BLOCKED_OBSTRUCTION_FRAME_INTERVAL_MILLISECONDS = 34
_AUTOMATIC_START_PROBE_INTERVAL_SECONDS = 5.0
_AUTOMATIC_START_WEAK_OCCUPANCY_RATIO = 0.75
# After these states the tracker has no settled observation, so its next
# observation cannot register a move.
_ILLEGAL_CORRECTION_FALLBACK_MILLISECONDS = 2000
_ALIGNMENT_REMAP_PROTECTED_TRACKER_STATES = frozenset(
    {
        "candidate",
        "pending-capture",
        "pending-castling",
        "pending-en-passant",
        "accepted",
        "illegal-removal",
        "illegal-relocation",
        "illegal-board-change",
    }
)
_PROJECT_TURN_INDICATOR_SETTING = "chess/project_turn_indicator"
_WINDOW_GEOMETRY_SETTING = "window/main_geometry"
_WINDOW_SCREEN_SETTING = "window/main_screen"
_WINDOW_X_OFFSET_SETTING = "window/main_x_offset"
_WINDOW_Y_OFFSET_SETTING = "window/main_y_offset"
_WINDOW_WIDTH_SETTING = "window/main_width"
_WINDOW_HEIGHT_SETTING = "window/main_height"
_WINDOW_MAXIMIZED_SETTING = "window/main_maximized"

@dataclass
class _PendingPromotionSelection:
    move: tuple[tuple[int, int], tuple[int, int]]
    edge: PromotionEdge
    camera_polygons: PromotionPolygons
    reference_frame: ImageArray
    stage: str = "choices"
    piece: PromotionPiece | None = None
    generation: int = 0
    quiet_probe_available: bool = False
    last_manipulation_frame: ImageArray | None = None
    blackout_frame: ImageArray | None = None
    blackout_ready: bool = False
    manual_fen: str | None = None
    manual_controller: LichessGameController | None = None


@dataclass
class _OfflineBoardSelection:
    fen: str
    source: Square


@dataclass(frozen=True)
class _FreshFrameTiming:
    sequence: int
    frame_age_seconds: float
    start_interval_seconds: float | None
    processing_seconds: float
    coalesced_frames: int


class _FreshFrameDispatcher:
    def __init__(
        self,
        process: Callable[[int], None],
        schedule: Callable[[int, Callable[[], None]], None],
        *,
        minimum_start_interval_milliseconds: (
            int | Callable[[], int]
        ) = _GAMEPLAY_FRAME_INTERVAL_MILLISECONDS,
        clock: Callable[[], float] = monotonic,
        observe: Callable[[_FreshFrameTiming], None] | None = None,
    ) -> None:
        if (
            isinstance(minimum_start_interval_milliseconds, int)
            and minimum_start_interval_milliseconds < 0
        ):
            raise ValueError("Minimum start interval cannot be negative.")
        self._process = process
        self._schedule_callback = schedule
        self._minimum_start_interval_milliseconds = (
            minimum_start_interval_milliseconds
        )
        self._clock = clock
        self._observe = observe
        self._pending_sequence = 0
        self._pending_offered_at: float | None = None
        self._processed_sequence = 0
        self._scheduled = False
        self._running = False
        self._stopped = False
        self._last_started_at: float | None = None

    def offer(self, sequence: int) -> None:
        if self._stopped or sequence <= self._pending_sequence:
            return
        self._pending_sequence = sequence
        self._pending_offered_at = self._clock()
        self._schedule()

    def stop(self) -> None:
        self._stopped = True

    def _schedule(self) -> None:
        if self._scheduled or self._running or self._stopped:
            return
        self._scheduled = True
        delay_milliseconds = 0
        if self._last_started_at is not None:
            interval_milliseconds = (
                self._minimum_start_interval_milliseconds()
                if callable(self._minimum_start_interval_milliseconds)
                else self._minimum_start_interval_milliseconds
            )
            if interval_milliseconds < 0:
                raise ValueError("Minimum start interval cannot be negative.")
            remaining = (
                self._last_started_at
                + interval_milliseconds / 1000
                - self._clock()
            )
            delay_milliseconds = max(0, ceil(remaining * 1000))
        self._schedule_callback(delay_milliseconds, self._drain)

    def _drain(self) -> None:
        self._scheduled = False
        if self._running or self._stopped:
            return
        sequence = self._pending_sequence
        if sequence <= self._processed_sequence:
            return
        self._running = True
        started_at = self._clock()
        start_interval = (
            None
            if self._last_started_at is None
            else max(0.0, started_at - self._last_started_at)
        )
        frame_age = (
            0.0
            if self._pending_offered_at is None
            else max(0.0, started_at - self._pending_offered_at)
        )
        coalesced_frames = max(0, sequence - self._processed_sequence - 1)
        self._last_started_at = started_at
        try:
            self._process(sequence)
        finally:
            finished_at = self._clock()
            self._processed_sequence = sequence
            self._running = False
            if self._observe is not None:
                self._observe(
                    _FreshFrameTiming(
                        sequence,
                        frame_age,
                        start_interval,
                        max(0.0, finished_at - started_at),
                        coalesced_frames,
                    )
                )
        if self._pending_sequence > sequence:
            self._schedule()


_LICHESS_AI_LEVEL_SETTING = "lichess/ai_level"
_LICHESS_AI_COLOR_SETTING = "lichess/ai_color"
_LICHESS_AI_CLOCK_SETTING = "lichess/ai_clock"
_LICHESS_AI_CLOCK_ENABLED_SETTING = "lichess/ai_clock_enabled"
_LICHESS_AI_CLOCK_MINUTES_SETTING = "lichess/ai_clock_minutes"
_LICHESS_AI_CLOCK_LIMIT_SETTING = "lichess/ai_clock_limit_seconds"
_LICHESS_AI_CLOCK_INCREMENT_SETTING = "lichess/ai_clock_increment_seconds"
_PIECE_POSITION_SETTING = "pieces/accepted_position"
_GAME_MODE_SETTING = "game/mode"
_LEGAL_GAME_FEN_SETTING = "game/offline_fen"
_OFFLINE_TURN_INFERENCE_SETTING = "game/offline_turn_inference_pending"
_OFFLINE_CAMERA_PAUSED_SETTING = "game/offline_camera_paused"
_OFFLINE_CAMERA_PAUSED_MESSAGE = (
    "Camera tracking paused; it will resume when the physical board matches the UI."
)
_OFFLINE_CORRECTION_CONFIRMATION_MESSAGE = (
    "Check every piece against the displayed board, then use Game > Confirm physical board matches."
)
_OFFLINE_CLOCK_ENABLED_SETTING = "game/offline_clock_enabled"
_OFFLINE_CLOCK_INITIAL_MINUTES_SETTING = "game/offline_clock_initial_minutes"
_OFFLINE_CLOCK_INCREMENT_SECONDS_SETTING = (
    "game/offline_clock_increment_seconds"
)
_OFFLINE_CLOCK_WHITE_TIME_SETTING = "game/offline_clock_white_time_ms"
_OFFLINE_CLOCK_BLACK_TIME_SETTING = "game/offline_clock_black_time_ms"
_OFFLINE_CLOCK_HAS_STARTED_SETTING = "game/offline_clock_has_started"
_BOARD_ORIENTATION_SETTING = "board/automatic_clockwise_quarter_turns"
_BOARD_FLIPPED_SETTING = "ui/board_flipped"
_MOVE_HISTORY_CONTINUOUS_SETTING = "ui/move_history_continuous"
_INTERACTION_FONT_POINT_SIZE = 12
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_INTEGRATED_CAMERA_TERMS = (
    "built-in",
    "builtin",
    "front camera",
    "integrated",
    "internal",
    "user facing",
)
_LICHESS_CLOCK_LIMITS_SECONDS = (
    0,
    15,
    30,
    45,
    60,
    90,
    120,
    180,
    240,
    300,
    360,
    420,
    480,
    540,
    600,
    660,
    720,
    780,
    840,
    900,
    960,
    1020,
    1080,
    1140,
    1200,
    1500,
    1800,
    2100,
    2400,
    2700,
    3600,
    4500,
    5400,
    6300,
    7200,
    8100,
    9000,
    9900,
    10800,
)
_LICHESS_CLOCK_INCREMENTS_SECONDS = (
    *range(0, 21),
    25,
    30,
    35,
    40,
    45,
    60,
)


def _turn_indicator_state(
    game_mode: GameMode,
    legal_game: LegalGame,
) -> tuple[str, str] | None:
    if game_mode != "offline-game":
        return None
    status = legal_game.status
    if status.is_game_over:
        return "#808080", f"Game over: {status.result}"
    if status.turn == "white":
        return "#ffffff", "White to move"
    return "#000000", "Black to move"


def _inferred_offline_games(
    position: Position,
) -> tuple[LegalGame, LegalGame]:
    return (
        LegalGame(
            position_fen_with_inferred_rights(position, turn="white")
        ),
        LegalGame(
            position_fen_with_inferred_rights(position, turn="black")
        ),
    )


def _inferred_offline_game_for_source(
    position: Position,
    source: tuple[int, int],
) -> LegalGame | None:
    piece = position.get(source)
    if piece is None:
        return None
    turn: Literal["white", "black"] = (
        "white" if piece.isupper() else "black"
    )
    return LegalGame(
        position_fen_with_inferred_rights(position, turn=turn)
    )


def _illegal_correction_message(
    move: tuple[tuple[int, int], tuple[int, int]],
    legal_game: LegalGame,
) -> str:
    source, destination = move
    source_name = square_name(source)
    destination_name = square_name(destination)
    turn = legal_game.status.turn.capitalize()
    if source == destination:
        return (
            f"Illegal physical removal from {source_name} rejected. "
            f"The accepted position requires the piece on {source_name}. "
            f"{turn} to move. Return the piece to {source_name}, then make "
            f"a {turn} move."
        )
    legal_destinations = legal_game.legal_destinations(source)
    prefix = (
        f"Illegal physical move {source_name}-{destination_name} rejected. "
        f"The physical piece is on {destination_name}; the accepted position "
        f"requires it on {source_name}. {turn} to move. "
    )
    if not legal_destinations:
        return (
            f"{prefix}This piece has no legal move now. Return it from "
            f"{destination_name} to {source_name}, then make a {turn} move."
        )
    destination_list = ", ".join(
        square_name(square) for square in legal_destinations
    )
    return (
        f"{prefix}Move it from {destination_name} back to {source_name}, "
        f"or directly to a legal destination: {destination_list}."
    )


def _accepted_position_message(legal_game: LegalGame) -> str:
    status = legal_game.status
    if status.is_game_over:
        return f"Board matches the accepted position. Game over: {status.result}."
    return (
        "Board matches the accepted position. "
        f"{status.turn.capitalize()} to move."
    )


def _reference_tracking_status_message(
    update: ReferenceTrackerUpdate,
) -> str | None:
    if update.state in ("activity", "settling", "candidate"):
        return None
    if update.state == "waiting-for-clear":
        return "Move your hand and other objects away from the board."
    if update.state == "ambiguous":
        return (
            "Board change is unclear. Restore the accepted position, then "
            "move one piece at a time."
        )
    return update.message


def _format_lichess_clock(milliseconds: int) -> str:
    total_seconds = max(0, milliseconds) // 1000
    hours, remainder = divmod(total_seconds, 60 * 60)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}.{minutes:02d}:{seconds:02d}"
    return f"{minutes}:{seconds:02d}"


def _format_projected_lichess_clock(milliseconds: int) -> str:
    clock = _format_lichess_clock(milliseconds)
    if "." in clock:
        return clock
    minutes, separator, seconds = clock.partition(":")
    return f"{minutes.zfill(2)}{separator}{seconds}"


def _browser_clock_milliseconds(text: str) -> tuple[int, int]:
    whole, _, fraction = text.partition(".")
    seconds = 0
    for part in whole.split(":"):
        seconds = seconds * 60 + int(part)
    return seconds * 1000 + int(fraction.ljust(3, "0")), len(fraction)


@dataclass(frozen=True)
class _LichessClockDisplay:
    game_id: str
    turn: PlayerColor
    observed_at: float
    white_ms: float
    black_ms: float

    def advance(
        self, turn: PlayerColor, now: float, targets: tuple[int, int] | None,
    ) -> "_LichessClockDisplay":
        elapsed = max(0.0, now - self.observed_at) * 1000
        limit = elapsed * 0.25

        def advance_side(shown: float, target: int | None, running: bool) -> float:
            nominal = shown - elapsed if running else shown
            correction = 0.0 if target is None else max(-limit, min(limit, target - nominal))
            return max(0.0, nominal + correction)

        return _LichessClockDisplay(
            self.game_id, turn, now,
            advance_side(self.white_ms, targets[0] if targets else None, self.turn == "white"),
            advance_side(self.black_ms, targets[1] if targets else None, self.turn == "black"),
        )


def _format_live_lichess_clock(milliseconds: float, precision: int, *, projected: bool) -> str:
    whole = (
        _format_projected_lichess_clock(int(milliseconds))
        if projected else _format_lichess_clock(int(milliseconds))
    )
    if not precision or milliseconds >= 60_000:
        return whole
    fraction = f"{int(milliseconds) % 1000:03d}"[:precision]
    return f"{whole}.{fraction}"


def _lichess_display_clock_times(
    state: LichessGameState,
) -> tuple[int, int]:
    white_time_ms = state.white_time_ms
    black_time_ms = state.black_time_ms
    if state.status == "outoftime":
        if state.winner == "white":
            black_time_ms = 0
        elif state.winner == "black":
            white_time_ms = 0
    return white_time_ms, black_time_ms


def _displayed_lichess_clock_state(
    state: LichessGameState,
    *,
    elapsed_ms: int,
    clocks_available: bool,
) -> LichessGameState:
    if (
        not clocks_available
        or state.result != "*"
        or state.status not in ("created", "started")
    ):
        return state
    elapsed_ms = max(0, elapsed_ms)
    if state.turn == "white":
        return replace(
            state,
            white_time_ms=max(0, state.white_time_ms - elapsed_ms),
        )
    return replace(
        state,
        black_time_ms=max(0, state.black_time_ms - elapsed_ms),
    )


def _lichess_terminal_status(state: LichessGameState) -> str:
    if state.status == "outoftime":
        if state.winner == "white":
            return f"Black lost on time; result {state.result}"
        if state.winner == "black":
            return f"White lost on time; result {state.result}"
        return f"Game ended on time; result {state.result}"
    return f"{state.status}; result {state.result}"


def _lichess_game_information(
    game: LichessGameFull,
    *,
    clocks_available: bool,
) -> tuple[str, str, str, str, str]:
    def player_text(player: LichessPlayer) -> str:
        color = player.color.capitalize()
        rating = f" ({player.rating})" if player.rating is not None else ""
        return f"{color}: {player.name}{rating}"

    state = game.state
    white_time_ms, black_time_ms = _lichess_display_clock_times(state)
    white_clock = (
        _format_lichess_clock(white_time_ms)
        if clocks_available
        else "--:--"
    )
    black_clock = (
        _format_lichess_clock(black_time_ms)
        if clocks_available
        else "--:--"
    )
    if state.result == "*":
        status = (
            f"Status: {state.status}; {state.turn.capitalize()} to move"
        )
    else:
        status = f"Status: {_lichess_terminal_status(state)}"
    if state.white_draw_offer:
        status += "; White offers a draw"
    if state.black_draw_offer:
        status += "; Black offers a draw"
    return (
        player_text(game.black),
        f"Black clock: {black_clock}",
        player_text(game.white),
        f"White clock: {white_clock}",
        status,
    )


def _current_lichess_game_text(
    game: LichessGameFull,
    *,
    clocks_available: bool,
    synchronization_status: str,
) -> str:
    information = _lichess_game_information(
        game,
        clocks_available=clocks_available,
    )
    return "\n".join(
        (
            f"Game ID: {game.game_id}",
            *information,
            f"Physical synchronization: {synchronization_status}",
        )
    )


def _can_start_new_lichess_game(
    state: LichessGameState | None,
) -> bool:
    return (
        state is None
        or state.result != "*"
        or state.status not in ("created", "started")
    )


def _lichess_draw_offer_flags(
    state: LichessGameState,
    player_color: PlayerColor,
) -> tuple[bool, bool]:
    if player_color == "white":
        return state.white_draw_offer, state.black_draw_offer
    return state.black_draw_offer, state.white_draw_offer


def _can_abort_lichess_game(game: LichessGameFull | None) -> bool:
    return (
        game is not None
        and game.initial_fen == LegalGame().fen
        and len(game.state.moves) < 2
        and not _can_start_new_lichess_game(game.state)
    )


def _physical_promotion_edge(
    move: tuple[tuple[int, int], tuple[int, int]],
    board_quarter_turns: int,
) -> PromotionEdge:
    destination_row = move[1][0]
    if destination_row not in (0, 7):
        raise ValueError(
            "Promotion destination is not on a promotion rank."
        )
    return _physical_rank_edge(destination_row, board_quarter_turns)


def _physical_rank_edge(row: int, board_quarter_turns: int) -> PromotionEdge:
    physical_row, physical_column = rotate_square(
        row,
        4,
        board_quarter_turns,
    )
    if physical_row == 0:
        return "top"
    if physical_row == 7:
        return "bottom"
    if physical_column == 0:
        return "left"
    return "right"


def _projected_turn_player(
    enabled: bool,
    game_mode: GameMode,
    offline_game: LegalGame,
    lichess_state: LichessGameState | None,
    lichess_physical_turn: PlayerColor | None = None,
) -> PlayerColor | None:
    if not enabled:
        return None
    if lichess_state is not None:
        if lichess_state.result != "*":
            return None
        return lichess_physical_turn or lichess_state.turn
    if game_mode != "offline-game" or offline_game.status.result != "*":
        return None
    return offline_game.status.turn


def _lichess_game_state_message(state: LichessGameState) -> str:
    return (
        f"Lichess: {state.turn.capitalize()} to move; "
        f"White {_format_lichess_clock(state.white_time_ms)}, "
        f"Black {_format_lichess_clock(state.black_time_ms)}; "
        f"status {state.status}; result {state.result}."
    )


def _format_san_move_history(
    history: Sequence[SanMove],
    *,
    continuous: bool = False,
) -> str:
    rows: list[tuple[int, str, str]] = []
    for move in history:
        if (
            move.turn == "black"
            and rows
            and rows[-1][0] == move.move_number
            and rows[-1][2] == ""
        ):
            number, white, _black = rows[-1]
            rows[-1] = number, white, move.san
        elif move.turn == "white":
            rows.append((move.move_number, move.san, ""))
        else:
            rows.append((move.move_number, "", move.san))
    formatted_rows: list[str] = []
    for number, white, black in rows:
        if not white:
            formatted_rows.append(f"{number}... {black}")
        elif black:
            formatted_rows.append(f"{number}. {white} {black}")
        else:
            formatted_rows.append(f"{number}. {white}")
    return (" " if continuous else "\n").join(formatted_rows)


def _lichess_turn_indicator_state(
    state: LichessGameState,
    physical_turn: PlayerColor | None = None,
) -> tuple[str, str]:
    if state.result != "*":
        return "#808080", f"Lichess game over: {state.result}"
    turn = physical_turn or state.turn
    if turn == "white":
        return "#ffffff", "White to move physically"
    return "#000000", "Black to move physically"


def _lichess_polling_snapshot_message(
    snapshot: LichessPollingSnapshot,
) -> str:
    game = snapshot.game
    state = game.state
    clock_text = (
        f"White {_format_lichess_clock(state.white_time_ms)}, "
        f"Black {_format_lichess_clock(state.black_time_ms)}; "
        if snapshot.clocks_available
        else "clocks unavailable for this game; "
    )
    if state.result != "*":
        return (
            f"Lichess game {game.game_id}: "
            f"{game.white.name} (White) vs {game.black.name} (Black). "
            f"{clock_text}{_lichess_terminal_status(state)}. "
            "Connected by polling."
        )
    return (
        f"Lichess game {game.game_id}: "
        f"{game.white.name} (White) vs {game.black.name} (Black). "
        f"{state.turn.capitalize()} to move; {clock_text}"
        f"status {state.status}; result {state.result}. "
        "Connected by polling."
    )


def _ongoing_game_label(game: OngoingGame) -> str:
    turn = "your turn" if game.is_my_turn else "opponent's turn"
    return (
        f"{game.opponent_name} - playing {game.color.capitalize()}, "
        f"{turn} - {game.game_id}"
    )


def _ongoing_game_choice_label(game: OngoingGame) -> str:
    turn = "your turn" if game.is_my_turn else "opponent's turn"
    return (
        f"{game.opponent_name} - playing {game.color.capitalize()}, {turn}"
    )


def _projected_last_move(
    notation: str | None, turn: PlayerColor,
) -> tuple[PlayerColor, str] | None:
    if notation is None:
        return None
    mover: PlayerColor = "black" if turn == "white" else "white"
    return mover, notation


def _lichess_board_state(
    state: LichessGameState,
) -> tuple[
    Position,
    tuple[tuple[int, int], tuple[int, int]] | None,
]:
    position = LegalGame(state.fen).position
    if not state.moves:
        return position, None
    uci = state.moves[-1]
    if len(uci) < 4:
        raise ValueError("A Lichess move must contain two squares.")
    return position, (
        _ui_square_from_name(uci[:2]),
        _ui_square_from_name(uci[2:4]),
    )


def _ui_square_from_name(name: str) -> tuple[int, int]:
    if (
        len(name) != 2
        or name[0] not in "abcdefgh"
        or name[1] not in "12345678"
    ):
        raise ValueError(f"Invalid chess square: {name}")
    return 8 - int(name[1]), ord(name[0]) - ord("a")


def _draw_board_guide(frame: ImageArray, grid: FloatArray) -> ImageArray:
    guided = frame.copy()
    outer = np.asarray(grid, dtype=np.float32)[[0, 0, 8, 8], [0, 8, 8, 0]]
    cv2.polylines(
        guided,
        [np.round(outer).astype(np.int32).reshape(-1, 1, 2)],
        True,
        (0, 255, 0),
        3,
        cv2.LINE_AA,
    )
    height, width = guided.shape[:2]
    framing = board_edge_camera_framing((height, width), grid)
    band_color = (0, 255, 0) if framing.fits else (0, 0, 255)
    cv2.polylines(
        guided,
        [
            np.round(board_edge_band_polygon(grid))
            .astype(np.int32)
            .reshape(-1, 1, 2)
        ],
        True,
        band_color,
        2,
        cv2.LINE_AA,
    )
    bar = 12
    bars = {
        "left": ((0, 0), (bar, height - 1)),
        "right": ((width - 1 - bar, 0), (width - 1, height - 1)),
        "top": ((0, 0), (width - 1, bar)),
        "bottom": ((0, height - 1 - bar), (width - 1, height - 1)),
    }
    for edge in framing.short_edges:
        cv2.rectangle(guided, *bars[edge], (0, 0, 255), -1)
    return guided


def _camera_framing_report(
    frame_shape: tuple[int, int],
    camera_grid: FloatArray,
) -> tuple[str | None, dict[str, float]]:
    framing = board_edge_camera_framing(frame_shape, camera_grid)
    visible = {
        edge: round(squares, 2)
        for edge, squares in framing.visible_squares.items()
    }
    if framing.fits:
        return None, visible
    required = f"{framing.required_squares:g}"
    edges = ", ".join(
        f"{edge} {squares:.1f} of {required} squares"
        for edge, squares in framing.short_edges.items()
    )
    return (
        "The camera picture cuts off part of the required obstruction view "
        f"around the board ({edges}). Move the camera back or zoom out, then "
        "recalibrate.",
        visible,
    )


def _diagnostic_position(position: Position) -> dict[str, PieceCode]:
    return {
        square_name(square): piece
        for square, piece in sorted(position.items())
    }


def _silent_message_box(
    parent: QWidget | None,
    title: str,
    text: str,
) -> QMessageBox:
    # Windows plays its alert sound according to the message icon.
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.NoIcon)
    box.setWindowTitle(title)
    box.setText(text)
    return box


def _show_message(parent: QWidget | None, title: str, text: str) -> None:
    box = _silent_message_box(parent, title, text)
    box.setStandardButtons(QMessageBox.StandardButton.Ok)
    box.exec()


def _confirm(parent: QWidget | None, title: str, text: str) -> bool:
    box = _silent_message_box(parent, title, text)
    box.setStandardButtons(
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
    )
    box.setDefaultButton(QMessageBox.StandardButton.No)
    box.exec()
    return (
        box.clickedButton() is box.button(QMessageBox.StandardButton.Yes)
    )


def _is_external_camera(
    description: str,
    position: QCameraDevice.Position,
) -> bool:
    normalized_description = description.casefold()
    return (
        position == QCameraDevice.Position.UnspecifiedPosition
        and not any(
            term in normalized_description
            for term in _INTEGRATED_CAMERA_TERMS
        )
    )


def _resolve_camera_index(
    device_names: Sequence[str],
    device_keys: Sequence[str],
    saved_key: str,
    selector: str | None,
) -> int | None:
    if not device_names or len(device_names) != len(device_keys):
        raise RuntimeError("No usable camera devices were found.")

    if selector is not None:
        if selector.isdecimal():
            index = int(selector)
            if 0 <= index < len(device_names):
                return index
            raise RuntimeError(
                f"Camera index {index} is outside the available range "
                f"0-{len(device_names) - 1}."
            )

        matching_indices = [
            index
            for index, name in enumerate(device_names)
            if selector.casefold() in name.casefold()
        ]
        if len(matching_indices) == 1:
            return matching_indices[0]
        if not matching_indices:
            raise RuntimeError(f'No camera name contains "{selector}".')
        raise RuntimeError(f'Camera name "{selector}" is ambiguous.')

    if saved_key in device_keys:
        return device_keys.index(saved_key)
    return None


def _snapshot_board_detection(
    detector: BoardDetector,
    snapshot: ImageArray,
    calibration_result: CalibrationResult | None,
) -> BoardDetection | None:
    detection = detector.detect(snapshot)
    if detection is not None or calibration_result is None:
        return detection
    return replace(
        calibration_result.board_detection,
        grid_points=calibration_result.mapping.camera_grid.copy(),
        reprojection_error=None,
        method="verified calibrated camera grid",
    )


def _lichess_token_configuration_message() -> str:
    token = os.environ.get("LICHESS_TOKEN", "")
    return (
        "LICHESS_TOKEN is configured in the environment."
        if token.strip()
        else "LICHESS_TOKEN is not configured in the environment."
    )


def _stored_boolean(value: object, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value != 0
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in ("true", "1", "yes", "on"):
            return True
        if normalized in ("false", "0", "no", "off"):
            return False
    return default


def _stored_integer(value: object, default: int) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return default


def _stored_lichess_ai_clock(
    settings: QSettings,
) -> tuple[bool, int, int]:
    legacy_clock = str(
        settings.value(_LICHESS_AI_CLOCK_SETTING, "10+5")
    )
    legacy_defaults = {
        "unlimited": (False, 600, 5),
        "10+0": (True, 600, 0),
        "10+5": (True, 600, 5),
        "15+10": (True, 900, 10),
    }.get(legacy_clock, (True, 600, 5))
    enabled = _stored_boolean(
        settings.value(
            _LICHESS_AI_CLOCK_ENABLED_SETTING, legacy_defaults[0]
        ),
        legacy_defaults[0],
    )
    stored_minutes = _stored_integer(
        settings.value(_LICHESS_AI_CLOCK_MINUTES_SETTING, -1),
        -1,
    )
    migrated_limit = (
        stored_minutes * 60
        if stored_minutes * 60 in _LICHESS_CLOCK_LIMITS_SECONDS
        else legacy_defaults[1]
    )
    limit = _stored_integer(
        settings.value(_LICHESS_AI_CLOCK_LIMIT_SETTING, migrated_limit),
        migrated_limit,
    )
    if limit not in _LICHESS_CLOCK_LIMITS_SECONDS:
        limit = legacy_defaults[1]
    increment = _stored_integer(
        settings.value(
            _LICHESS_AI_CLOCK_INCREMENT_SETTING,
            legacy_defaults[2],
        ),
        legacy_defaults[2],
    )
    if increment not in _LICHESS_CLOCK_INCREMENTS_SECONDS:
        increment = legacy_defaults[2]
    return enabled, limit, increment


def _save_lichess_ai_defaults(
    settings: QSettings,
    level: int,
    color: str,
    clock_enabled: bool,
    clock_limit: int,
    clock_increment: int,
) -> None:
    settings.setValue(_LICHESS_AI_LEVEL_SETTING, level)
    settings.setValue(_LICHESS_AI_COLOR_SETTING, color)
    settings.setValue(_LICHESS_AI_CLOCK_ENABLED_SETTING, clock_enabled)
    settings.setValue(_LICHESS_AI_CLOCK_LIMIT_SETTING, clock_limit)
    settings.setValue(_LICHESS_AI_CLOCK_INCREMENT_SETTING, clock_increment)
    settings.sync()


def _lichess_clock_limit_label(seconds: int) -> str:
    if seconds < 60:
        return f"{seconds} seconds"
    minutes = seconds / 60
    displayed = (
        str(int(minutes))
        if minutes.is_integer()
        else f"{minutes:g}"
    )
    return f"{displayed} minutes"


def _populate_lichess_increment_choices(
    limit: QComboBox,
    increment: QComboBox,
    selected_increment: int,
) -> None:
    increment.blockSignals(True)
    increment.clear()
    for seconds in _LICHESS_CLOCK_INCREMENTS_SECONDS:
        if limit.currentData() == 0 and seconds == 0:
            continue
        increment.addItem(f"{seconds} seconds", seconds)
    selected_index = increment.findData(selected_increment)
    increment.setCurrentIndex(max(0, selected_index))
    increment.blockSignals(False)


def _persistent_choice_options(
    available: Sequence[tuple[str, str]],
    remembered_id: str,
    remembered_label: str,
) -> tuple[tuple[tuple[str, str], ...], int]:
    options = list(available)
    for index, (_label, identity) in enumerate(options):
        if identity == remembered_id:
            return tuple(options), index
    if remembered_id:
        label = remembered_label or remembered_id
        options.append((f"{label} (unavailable)", remembered_id))
        return tuple(options), len(options) - 1
    return tuple(options), -1


def _set_readable_interaction_font(widget: QWidget) -> None:
    font = widget.font()
    font.setPointSize(
        max(font.pointSize(), _INTERACTION_FONT_POINT_SIZE)
    )
    widget.setFont(font)


def _configure_lichess_control_button(
    button: QToolButton,
    symbol: str,
    accessible_name: str,
    tooltip: str,
    *,
    enabled: bool,
) -> None:
    button.setText(symbol)
    button.setAccessibleName(accessible_name)
    button.setToolTip(tooltip)
    button.setEnabled(enabled)
    button.setAutoRaise(True)
    button.setMinimumSize(40, 36)
    font = button.font()
    font.setPointSize(max(font.pointSize(), 18))
    button.setFont(font)


def _restore_window_geometry(
    window: QMainWindow,
    stored_geometry: object,
) -> bool:
    if isinstance(stored_geometry, QByteArray):
        geometry = stored_geometry
    elif isinstance(stored_geometry, (bytes, bytearray)):
        geometry = QByteArray(bytes(stored_geometry))
    else:
        return False
    return not geometry.isEmpty() and window.restoreGeometry(geometry)


def _save_window_placement(
    window: QMainWindow,
    settings: QSettings,
) -> None:
    settings.setValue(_WINDOW_GEOMETRY_SETTING, window.saveGeometry())
    screen = window.screen()
    if screen is not None:
        geometry = (
            window.normalGeometry()
            if window.isMaximized()
            else window.geometry()
        )
        available = screen.availableGeometry()
        settings.setValue(_WINDOW_SCREEN_SETTING, screen.name())
        settings.setValue(
            _WINDOW_X_OFFSET_SETTING,
            geometry.x() - available.x(),
        )
        settings.setValue(
            _WINDOW_Y_OFFSET_SETTING,
            geometry.y() - available.y(),
        )
        settings.setValue(_WINDOW_WIDTH_SETTING, geometry.width())
        settings.setValue(_WINDOW_HEIGHT_SETTING, geometry.height())
        settings.setValue(_WINDOW_MAXIMIZED_SETTING, window.isMaximized())
    settings.sync()


def _restore_window_placement(
    window: QMainWindow,
    settings: QSettings,
) -> bool:
    screen_name = str(settings.value(_WINDOW_SCREEN_SETTING, ""))
    screen = next(
        (
            candidate
            for candidate in QGuiApplication.screens()
            if candidate.name() == screen_name
        ),
        None,
    )
    width = settings.value(_WINDOW_WIDTH_SETTING)
    height = settings.value(_WINDOW_HEIGHT_SETTING)
    x_offset = settings.value(_WINDOW_X_OFFSET_SETTING)
    y_offset = settings.value(_WINDOW_Y_OFFSET_SETTING)
    if (
        screen is not None
        and isinstance(width, int)
        and isinstance(height, int)
        and isinstance(x_offset, int)
        and isinstance(y_offset, int)
        and width > 0
        and height > 0
    ):
        available = screen.availableGeometry()
        restored_width = min(width, available.width())
        restored_height = min(height, available.height())
        restored_x = available.x() + max(
            0,
            min(x_offset, available.width() - restored_width),
        )
        restored_y = available.y() + max(
            0,
            min(y_offset, available.height() - restored_height),
        )
        window.setGeometry(
            restored_x,
            restored_y,
            restored_width,
            restored_height,
        )
        if _stored_boolean(
            settings.value(_WINDOW_MAXIMIZED_SETTING, False),
            False,
        ):
            window.setWindowState(
                window.windowState() | Qt.WindowState.WindowMaximized
            )
        return True
    return _restore_window_geometry(
        window,
        settings.value(_WINDOW_GEOMETRY_SETTING),
    )


class LichessGameSelectionDialog(QDialog):
    def __init__(
        self,
        games: tuple[OngoingGame, ...],
        parent: QWidget | None = None,
    ) -> None:
        if len(games) < 2:
            raise ValueError(
                "The Lichess game chooser requires multiple games."
            )
        super().__init__(parent)
        self._games = games
        self.setWindowTitle("Select Lichess game")
        self._selector = QComboBox()
        for game in games:
            self._selector.addItem(
                _ongoing_game_choice_label(game),
                game.game_id,
            )
        self._details = QLabel()
        self._details.setWordWrap(True)
        self._board = ChessboardWidget()
        self._board.setMinimumSize(360, 360)
        self._board.flip_requested.connect(self._board.set_flipped)
        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        self._selector.currentIndexChanged.connect(self._update_preview)

        layout = QVBoxLayout()
        layout.addWidget(QLabel("Choose the Lichess game to follow:"))
        layout.addWidget(self._selector)
        layout.addWidget(self._details)
        layout.addWidget(self._board, 1)
        layout.addWidget(self._buttons)
        self.setLayout(layout)
        self.resize(560, 620)
        self._update_preview(0)

    @property
    def selected_game_id(self) -> str:
        return self._games[self._selector.currentIndex()].game_id

    def _update_preview(self, index: int) -> None:
        if not 0 <= index < len(self._games):
            return
        game = self._games[index]
        self._board.set_flipped(game.color == "black")
        position = LegalGame(game.current_fen).position
        self._board.set_pieces(position)
        self._board.set_occupied_squares(position)
        last_move = (
            None
            if game.last_move is None
            else (
                _ui_square_from_name(game.last_move[:2]),
                _ui_square_from_name(game.last_move[2:4]),
            )
        )
        self._board.set_last_move(last_move)
        turn_owner = "your" if game.is_my_turn else "the opponent's"
        self._details.setText(
            f"Opponent: {game.opponent_name}. "
            f"You play {game.color.capitalize()}. "
            f"It is {turn_owner} turn."
        )


class LichessAiGameDialog(QDialog):
    def __init__(
        self,
        *,
        level: int = 4,
        color: AiChallengeColor = "white",
        clock_enabled: bool = True,
        clock_limit_seconds: int = 600,
        clock_increment_seconds: int = 5,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("New Lichess AI game")
        self._level = QSpinBox()
        self._level.setRange(1, 8)
        self._level.setValue(min(8, max(1, level)))
        self._color = QComboBox()
        for label, value in (
            ("White", "white"),
            ("Black", "black"),
            ("Random", "random"),
        ):
            self._color.addItem(label, value)
        color_index = self._color.findData(color)
        self._color.setCurrentIndex(max(0, color_index))
        self._clock_enabled = QCheckBox("Use a clock")
        self._clock_enabled.setChecked(clock_enabled)
        self._clock_limit = QComboBox()
        self._clock_limit.setObjectName("lichessClockLimit")
        for seconds in _LICHESS_CLOCK_LIMITS_SECONDS:
            self._clock_limit.addItem(
                _lichess_clock_limit_label(seconds), seconds
            )
        limit_index = self._clock_limit.findData(clock_limit_seconds)
        self._clock_limit.setCurrentIndex(max(0, limit_index))
        self._clock_increment = QComboBox()
        self._clock_increment.setObjectName("lichessClockIncrement")
        _populate_lichess_increment_choices(
            self._clock_limit,
            self._clock_increment,
            clock_increment_seconds
        )
        self._clock_limit.currentIndexChanged.connect(
            lambda _index: _populate_lichess_increment_choices(
                self._clock_limit,
                self._clock_increment,
                cast(int, self._clock_increment.currentData()),
            )
        )
        self._clock_enabled.toggled.connect(
            self._clock_limit.setEnabled
        )
        self._clock_enabled.toggled.connect(
            self._clock_increment.setEnabled
        )
        self._clock_limit.setEnabled(clock_enabled)
        self._clock_increment.setEnabled(clock_enabled)
        form = QFormLayout()
        form.addRow("AI level:", self._level)
        form.addRow("Your color:", self._color)
        form.addRow(self._clock_enabled)
        form.addRow("Initial time:", self._clock_limit)
        form.addRow("Increment:", self._clock_increment)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout()
        layout.addLayout(form)
        layout.addWidget(buttons)
        self.setLayout(layout)

    @property
    def preferences(self) -> tuple[int, AiChallengeColor, bool, int, int]:
        return (
            self._level.value(),
            cast(AiChallengeColor, self._color.currentData()),
            self._clock_enabled.isChecked(),
            cast(int, self._clock_limit.currentData()),
            cast(int, self._clock_increment.currentData()),
        )

    @property
    def configuration(
        self,
    ) -> tuple[int, AiChallengeColor, int | None, int | None]:
        level, color, clock_enabled, limit, increment = self.preferences
        return level, color, limit if clock_enabled else None, increment if clock_enabled else None


class CameraWindow(QMainWindow):

    def __init__(self, camera_selector: str | None) -> None:
        super().__init__()
        self._detector = BoardDetector()
        self._diagnostic_store = DiagnosticStore(
            _PROJECT_ROOT / "diagnostics",
            max_captures=100,
        )
        self._raw_camera_capture = RawCameraCaptureService(
            self._diagnostic_store
        )
        self._runtime_diagnostics = RuntimeDiagnosticLog(
            _PROJECT_ROOT / "diagnostics"
        )
        self._calibration_store = CalibrationStore(
            _PROJECT_ROOT / "calibrations"
        )
        self._focus_dialog: QMessageBox | None = None
        self._projector_lost = False
        self._focus_guide_grid: FloatArray | None = None
        self._camera_framing_dialog: QMessageBox | None = None
        self._reference_store = ReferenceImageStore(
            _PROJECT_ROOT / "calibrations" / "move_reference.npz"
        )
        self._settings = QSettings(
            _SETTINGS_ORGANIZATION,
            _SETTINGS_APPLICATION,
        )
        self._media_devices = QMediaDevices(self)
        self._requested_camera_selector = camera_selector
        self._devices = self._external_camera_devices()
        device_names = [device.description() for device in self._devices]
        device_keys = [self._device_key(device) for device in self._devices]
        saved_key = str(self._settings.value(_CAMERA_SETTING, ""))
        selected_index = (
            _resolve_camera_index(
                device_names,
                device_keys,
                saved_key,
                camera_selector,
            )
            if self._devices
            else None
        )

        self._camera: QCamera | None = None
        self._camera_awake_inhibitor = CameraAwakeInhibitor()
        self._active_device_index = -1
        self._projector_window = ProjectorWindow()
        self._board_illumination_percent = min(
            100,
            max(
                0,
                _stored_integer(
                    self._settings.value(
                        _BOARD_ILLUMINATION_SETTING,
                        20,
                    ),
                    20,
                ),
            ),
        )
        self._projector_window.set_board_illumination_percent(
            self._board_illumination_percent
        )
        self._projector_window.set_clock_offset_percent(
            min(
                MAX_CLOCK_OFFSET_PERCENT,
                max(0, _stored_integer(self._settings.value(_CLOCK_OFFSET_SETTING, 0), 0)),
            )
        )
        self._projector_window.set_show_last_move(
            _stored_boolean(self._settings.value(_SHOW_PROJECTED_LAST_MOVE_SETTING, False), False)
        )
        self._calibrator = ProjectorCalibrationController(
            self._projector_window,
            self._detector,
        )
        self._calibrator.status_changed.connect(
            self._projector_calibration_status
        )
        self._calibrator.progress_changed.connect(
            self._projector_calibration_progress
        )
        self._calibrator.active_changed.connect(
            self._projector_calibration_active
        )
        self._calibrator.completed.connect(self._projector_calibration_completed)
        self._calibrator.failed.connect(self._projector_calibration_failed)
        self._calibrator.attempt_failed.connect(
            self._projector_calibration_attempt_failed
        )
        self._alignment_monitor = AlignmentMonitor(
            self._detector,
            interval_milliseconds=200,
            measure_alignment=False,
        )
        self._alignment_monitor.status_changed.connect(
            self._alignment_monitor_status
        )
        self._alignment_monitor.calibration_error.connect(
            self._calibration_error
        )
        self._alignment_monitor.mapping_updated.connect(
            self._alignment_mapping_updated
        )
        self._alignment_monitor.mapping_verified.connect(
            self._alignment_mapping_verified
        )
        self._alignment_monitor.camera_grid_checked.connect(
            self._camera_grid_checked
        )
        self._alignment_monitor.recovery_projection_requested.connect(
            self._alignment_recovery_projection_requested
        )
        self._alignment_monitor.recovery_completed.connect(
            self._alignment_recovery_completed
        )
        self._alignment_monitor.recovery_failed.connect(
            self._alignment_recovery_failed
        )
        self._continuous_calibration = ContinuousCalibration(
            BoardDetector(), occupied_squares=self._occupied_calibration_squares,
        )
        self._continuous_calibration.output.connect(self._continuous_calibration_output)
        self._continuous_calibration.accepted.connect(self._continuous_calibration_accepted)
        self._continuous_calibration.status.connect(self._projector_calibration_status)
        self._continuous_calibration.suspended.connect(self._continuous_calibration_suspended)
        self._board_model_path = str(self._settings.value(_BOARD_MODEL_PATH_SETTING, ""))
        self._board_model_digest = str(self._settings.value(_BOARD_MODEL_DIGEST_SETTING, ""))
        self._board_model_selection = str(self._settings.value(_BOARD_MODEL_APPROVAL_SETTING, ""))
        self._recognition_model_lichess_game: str | None = None
        selected_board_model: BoardRecognitionModel | None = None
        if self._board_model_path or self._board_model_selection:
            try:
                if self._board_model_selection:
                    approval = approved_model(self._board_library_root(), self._board_model_selection)
                    self._board_model_path, self._board_model_digest = str(approval.artifact), approval.digest
                if not self._board_model_digest:
                    raise ValueError("The saved Board Recognition model has no artifact digest.")
                selected_board_model = load_playable_model(
                    Path(self._board_model_path), self._board_model_digest
                )
            except (OSError, ValueError) as error:
                QTimer.singleShot(
                    0, lambda message=str(error): _show_message(
                        self, "Board Recognition model",
                        f"{message}\n\nUsing the default model for this session.",
                    )
                )
                self._board_model_path = self._board_model_digest = ""
        self._occupancy_detector = BoardRecognitionDetector(model=selected_board_model)
        self._obstruction_model_path = str(self._settings.value(_OBSTRUCTION_MODEL_PATH_SETTING, ""))
        self._obstruction_model_digest = str(self._settings.value(_OBSTRUCTION_MODEL_DIGEST_SETTING, ""))
        self._obstruction_model_selection = str(self._settings.value(_OBSTRUCTION_MODEL_APPROVAL_SETTING, ""))
        self._obstruction_ai: ObstructionDetector | None = None
        self._obstruction_ai_gate = ObstructionClearGate()
        self._obstruction_ai_observed_at: float | None = None
        if self._obstruction_model_path or self._obstruction_model_selection:
            try:
                if self._obstruction_model_selection:
                    approval = obstruction_library.approved_model(
                        self._obstruction_library_root(), self._obstruction_model_selection,
                    )
                    self._obstruction_model_path = str(approval.artifact)
                    self._obstruction_model_digest = approval.digest
                model = load_evaluated_obstruction_model(
                    Path(self._obstruction_model_path), self._obstruction_model_digest,
                )
                self._obstruction_ai = ObstructionDetector(model)
            except (OSError, ValueError) as error:
                if self._obstruction_model_selection:
                    self._obstruction_model_path = self._obstruction_model_digest = ""
                QTimer.singleShot(0, lambda message=str(error): _show_message(
                    self, "Obstruction recognition model",
                    f"{message}\n\nPhysical recognition is paused. Select a valid model or Board-edge motion in Settings.",
                ))
        self._board_edge_activity_detector = BoardEdgeActivityDetector()
        self._obstruction_blocking = True
        self._obstruction_detected = False
        self._obstruction_frame: ImageArray | None = None
        self._obstruction_baseline_deadline: float | None = None
        self._obstruction_baseline_settling = BlackoutSettlingDetector(
            maximum_milliseconds=_OBSTRUCTION_BASELINE_RESET_SECONDS * 1000,
        )
        self._obstruction_crossing_started: float | None = None
        self._obstruction_crossing_reported = False
        self._board_edge_indicator_active = False
        self._obstruction_indicator_active = False
        self._board_edge_activity_suspended = False
        self._board_edge_indicator_active_since: float | None = None
        self._board_edge_indicator_last_stuck_diagnostic_at: float | None = None
        self._focus_pattern_preview_active = False
        self._projector_window.projection_changed.connect(
            self._end_focus_pattern_preview
        )
        self._projector_window.projection_changed.connect(
            self._reset_board_edge_activity_indicator
        )
        self._lichess_blackout_settling_detector = (
            BlackoutSettlingDetector()
        )
        self._offline_blackout_settling_detector = (
            BlackoutSettlingDetector()
        )
        self._promotion_activity_detector = (
            ManipulationSettlingDetector()
        )
        self._reference_move_tracker = ReferenceMoveTracker(piece_colour_model=selected_board_model)
        self._detection_timing = DetectionTimingMonitor()
        self._piece_synchronizer = PiecePositionSynchronizer()
        self._legal_game = LegalGame()
        self._offline_undo_game: LegalGame | None = None
        self._offline_undo_clocks: list[OfflineClockSnapshot] = []
        self._offline_clock_enabled = _stored_boolean(
            self._settings.value(_OFFLINE_CLOCK_ENABLED_SETTING, False),
            False,
        )
        self._offline_clock_initial_minutes = max(
            1,
            _stored_integer(
                self._settings.value(
                    _OFFLINE_CLOCK_INITIAL_MINUTES_SETTING, 10
                ),
                10,
            ),
        )
        self._offline_clock_increment_seconds = max(
            0,
            _stored_integer(
                self._settings.value(
                    _OFFLINE_CLOCK_INCREMENT_SECONDS_SETTING, 0
                ),
                0,
            ),
        )
        self._offline_clock = OfflineClock(
            self._offline_clock_initial_minutes * 60_000,
            self._offline_clock_increment_seconds * 1000,
        )
        self._game_mode: GameMode = "offline-game"
        self._offline_turn_inference_pending = False
        self._pending_offline_games: tuple[LegalGame, LegalGame] | None = None
        self._pending_offline_restore_game: LegalGame | None = None
        self._offline_mode_recovery_error: str | None = None
        self._startup_offline_reference_refresh_pending = False
        self._offline_restore_requested = False
        self._activate_offline_after_reset = False
        self._automatic_start_reset_recovery = False
        self._project_turn_indicator = _stored_boolean(
            self._settings.value(_PROJECT_TURN_INDICATOR_SETTING, True),
            True,
        )
        stored_promotion_mode = str(
            self._settings.value(_PROMOTION_MODE_SETTING, "auto-queen")
        )
        self._promotion_mode = (
            stored_promotion_mode
            if stored_promotion_mode
            in ("auto-queen", "select-promoted-piece")
            else "auto-queen"
        )
        self._pending_promotion_selection: (
            _PendingPromotionSelection | None
        ) = None
        self._lichess_thread: QThread | None = None
        self._lichess_worker: LichessConnectionWorker | None = None
        self._lichess_client: LichessReadOnlyClient | None = None
        self._lichess_submission_thread: QThread | None = None
        self._lichess_submission_worker: (
            LichessMoveSubmissionWorker | None
        ) = None
        self._lichess_game_action_thread: QThread | None = None
        self._lichess_game_action_worker: LichessGameActionWorker | None = None
        self._lichess_ai_creation_thread: QThread | None = None
        self._lichess_ai_creation_worker: (
            LichessAiGameCreationWorker | None
        ) = None
        self._pending_created_lichess_game_id: str | None = None
        self._pending_lichess_game_action: LichessGameAction | None = None
        self._draw_offer_game_id: str | None = None
        self._responded_draw_offer_game_id: str | None = None
        self._lichess_draw_offer_state_available = False
        self._abort_requested_game_id: str | None = None
        self._resign_requested_game_id: str | None = None
        self._pending_lichess_local_move: (
            tuple[tuple[int, int], tuple[int, int]] | None
        ) = None
        self._pending_lichess_local_uci: str | None = None
        self._pending_lichess_local_result: LegalMoveResult | None = None
        self._pending_lichess_compound_candidate: (
            CompoundMoveCandidate | None
        ) = None
        self._pending_lichess_telemetry_move_kind: str | None = None
        self._pending_lichess_telemetry_accepted_at: float | None = None
        self._lichess_disconnect_requested = False
        self._lichess_resync_game_id: str | None = None
        self._lichess_resync_last_frame: ImageArray | None = None
        self._lichess_resync_ready_at = 0.0
        self._close_pending = False
        self._lichess_game_id: str | None = None
        self._lichess_browser_attempted_games: set[str] = set()
        self._browser_clock_reader: BrowserClockReader | None = None
        self._preferred_lichess_game_id = str(
            self._settings.value(_LICHESS_GAME_SETTING, "")
        )
        self._last_lichess_game_prompt_ids: frozenset[str] | None = None
        self._lichess_player_color: PlayerColor | None = None
        self._lichess_opponent_name = ""
        self._lichess_game_controller: LichessGameController | None = None
        self._last_projected_lichess_uci: str | None = None
        self._lichess_guidance_projection_active = False
        self._lichess_guidance_blackout_pending = False
        self._lichess_guidance_reprojection_pending = False
        self._lichess_guidance_squares: (
            tuple[tuple[int, int], ...]
        ) = ()
        self._lichess_guidance_activity_logged = False
        self._offline_move_marking_active = False
        self._offline_move_marking_blackout_pending = False
        self._offline_move_marking_generation = 0
        self._illegal_correction_projection_active = False
        self._illegal_correction_blackout_pending = False
        self._illegal_correction_generation = 0
        self._illegal_move_clock_player: PlayerColor | None = None
        self._illegal_correction_physical_squares: (
            tuple[tuple[int, int], ...]
        ) = ()
        self._illegal_correction_last_projected_move: (
            tuple[tuple[int, int], ...] | None
        ) = None
        self._lichess_guidance_generation = 0
        self._latest_lichess_state: LichessGameState | None = None
        self._latest_lichess_game: LichessGameFull | None = None
        self._lichess_clocks_available = False
        self._lichess_clock_display: _LichessClockDisplay | None = None
        self._lichess_clock_snapshot_monotonic: float | None = None
        self._last_runtime_tracker_state: str | None = None
        self._runtime_diagnostics_error: str | None = None
        self._latest_stable_occupied_ui: (
            frozenset[tuple[int, int]] | None
        ) = None
        self._gameplay_occupancy_refresh_pending = False
        self._gameplay_confirmation_occupied_ui: (
            frozenset[tuple[int, int]] | None
        ) = None
        self._automatic_start_probe_ready_at = (
            monotonic() + _AUTOMATIC_START_PROBE_INTERVAL_SECONDS
        )
        self._reset_to_start_requested = False
        self._reconciliation_requested = False
        self._reconciliation_blackout_pending = False
        self._reconciliation_reference_acceptance_pending = False
        self._reconciliation_blackout_generation = 0
        self._last_rejected_move: (
            tuple[tuple[int, int], tuple[int, int]] | None
        ) = None
        self._illegal_board_change_squares: tuple[tuple[int, int], ...] = ()
        self._illegal_board_change_needs_confirmation = False
        self._camera_geometry_ready = False
        self._projector_validation_live = False
        self._projector_alignment_verified = False
        self._calibration_result: CalibrationResult | None = None
        self._verified_calibration_result: CalibrationResult | None = None
        self._calibration_fallback_mapping: MappingResult | None = None
        self._pending_alignment_mapping: (
            tuple[MappingResult, float] | None
        ) = None
        self._pending_alignment_mapping_generation = 0
        self._pending_alignment_mapping_verified = False
        self._remembered_board_square: tuple[int, int] | None = None
        self._selected_board_square: tuple[int, int] | None = None
        self._pending_board_square: tuple[int, int] | None = None
        self._latest_frame: ImageArray | None = None
        self._snapshot_visible = False
        self._clearance_view_visible = False
        self._current_pixmap: QPixmap | None = None

        self._capture_session = QMediaCaptureSession(self)
        self._video_sink = QVideoSink(self)
        self._video_sink.videoFrameChanged.connect(self._receive_video_frame)
        self._capture_session.setVideoSink(self._video_sink)
        self._camera_frame_sequence = 0
        self._offline_move_evidence = OfflineMoveConclusionEvidence()
        self._live_gameplay_telemetry = LiveGameplayTelemetry(
            on_unresolved=self._offline_move_evidence.flush_unresolved,
        )
        self._fresh_frame_callback: Callable[[], None] | None = None
        self._fresh_frame_timer = QTimer(self)
        self._fresh_frame_timer.setSingleShot(True)
        self._fresh_frame_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._fresh_frame_timer.timeout.connect(
            self._run_scheduled_fresh_frame
        )
        self._fresh_frame_dispatcher = _FreshFrameDispatcher(
            self._process_fresh_camera_frame,
            self._schedule_fresh_frame,
            minimum_start_interval_milliseconds=(
                self._fresh_frame_start_interval_milliseconds
            ),
            observe=self._record_fresh_frame_timing,
        )

        self._preview = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self._preview.setMinimumSize(480, 240)
        self._preview.setStyleSheet("background: #202020;")
        self._board_widget = ChessboardWidget()
        self._board_widget.setMinimumSize(240, 240)
        self._board_widget.set_left_aligned(True)
        self._move_history = QPlainTextEdit()
        self._move_history.setReadOnly(True)
        self._move_history.setLineWrapMode(
            QPlainTextEdit.LineWrapMode.WidgetWidth
        )
        self._move_history.setMinimumWidth(280)
        self._move_history.setPlainText("No moves recorded.")
        self._move_history_continuous = QCheckBox(
            "All moves on one line"
        )
        self._move_history_continuous.setChecked(
            _stored_boolean(
                self._settings.value(
                    _MOVE_HISTORY_CONTINUOUS_SETTING,
                    False,
                ),
                False,
            )
        )
        self._move_history_continuous.toggled.connect(
            self._move_history_layout_changed
        )
        self._lichess_board_widget = ChessboardWidget()
        self._lichess_board_widget.setMinimumSize(280, 280)
        self._board_widget.copy_fen_requested.connect(
            self._copy_physical_board_fen
        )
        self._board_widget.copy_board_requested.connect(
            self._copy_physical_board_image
        )
        self._lichess_board_widget.copy_fen_requested.connect(
            self._copy_lichess_board_fen
        )
        self._lichess_board_widget.copy_board_requested.connect(
            self._copy_lichess_board_image
        )
        self._current_lichess_game_action = QAction(
            "Current Lichess game...",
            self._lichess_board_widget,
        )
        self._current_lichess_game_action.setEnabled(False)
        self._current_lichess_game_action.triggered.connect(
            self._show_current_lichess_game
        )
        self._lichess_board_widget.addAction(
            self._current_lichess_game_action
        )
        self._board_flipped = _stored_boolean(
            self._settings.value(_BOARD_FLIPPED_SETTING, False),
            False,
        )
        for board in (self._board_widget, self._lichess_board_widget):
            board.set_flipped(self._board_flipped)
            board.flip_requested.connect(
                lambda flipped: CameraWindow._set_board_flipped(
                    self,
                    flipped,
                )
            )
        self._restore_piece_position()
        self._offline_board_selection: _OfflineBoardSelection | None = None
        self._offline_camera_paused = _stored_boolean(
            self._settings.value(_OFFLINE_CAMERA_PAUSED_SETTING, False), False,
        )
        self._offline_resync_last_frame: ImageArray | None = None
        self._offline_resync_confirmation: tuple[str, int] | None = None
        self._restore_game_mode()
        self._board_widget.setEnabled(False)
        self._board_widget.square_clicked.connect(self._board_square_clicked)
        self._board_widget.square_projection_requested.connect(self._project_board_square)
        self._board_quarter_turns = int(
            self._settings.value(_BOARD_ORIENTATION_SETTING, 0)
        ) % 4
        self._board_orientation_needs_detection = (
            not self._piece_synchronizer.initialized
        )
        self._piece_side_orientation_needs_detection = (
            not self._piece_synchronizer.initialized
        )

        self._camera_selector = QComboBox()
        self._camera_selector.setMaximumWidth(260)
        self._camera_selector.addItems(device_names)
        if selected_index is not None:
            self._camera_selector.setCurrentIndex(selected_index)
        else:
            self._camera_selector.setCurrentIndex(-1)
        self._camera_selector.setEnabled(bool(self._devices))
        self._game_mode_selector = QComboBox()
        self._game_mode_selector.setMaximumWidth(260)
        self._game_mode_selector.addItem(
            "Board setup / diagnostic",
            "diagnostic",
        )
        self._game_mode_selector.addItem("Offline legal game", "offline-game")
        self._game_mode_selector.setCurrentIndex(
            1 if self._game_mode == "offline-game" else 0
        )
        self._game_mode_selector.currentIndexChanged.connect(
            self._game_mode_changed
        )
        self._turn_indicator = QLabel()
        self._turn_indicator.setFixedSize(22, 22)
        self._turn_text = QLabel()
        self._undo_last_move_button = QPushButton("Undo last move")
        self._undo_last_move_button.clicked.connect(self._undo_last_offline_move)

        camera_layout = QHBoxLayout()
        camera_layout.addWidget(QLabel("Turn:"))
        camera_layout.addWidget(self._turn_indicator)
        camera_layout.addWidget(self._turn_text)
        camera_layout.addWidget(self._undo_last_move_button)
        camera_layout.addStretch(1)
        self._update_turn_indicator()

        self._offline_white_clock = QLabel("--:--")
        self._offline_black_clock = QLabel("--:--")
        self._offline_clock_status = QLabel("Paused")
        self._offline_clock_button = QPushButton("Start")
        self._offline_clock_button.clicked.connect(
            self._start_or_pause_offline_clock
        )
        self._offline_clock_reset_button = QPushButton("Reset")
        self._offline_clock_reset_button.clicked.connect(
            self._reset_offline_clock
        )
        offline_clock_layout = QHBoxLayout()
        offline_clock_layout.addWidget(QLabel("White:"))
        offline_clock_layout.addWidget(self._offline_white_clock)
        offline_clock_layout.addSpacing(12)
        offline_clock_layout.addWidget(QLabel("Black:"))
        offline_clock_layout.addWidget(self._offline_black_clock)
        offline_clock_layout.addSpacing(12)
        offline_clock_layout.addWidget(self._offline_clock_status)
        offline_clock_layout.addStretch(1)
        offline_clock_layout.addWidget(self._offline_clock_button)
        offline_clock_layout.addWidget(self._offline_clock_reset_button)
        self._offline_clock_panel = QGroupBox("Offline clock")
        self._offline_clock_panel.setLayout(offline_clock_layout)

        self._camera_status = QLabel()
        self._camera_status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._detection_status = QLabel(
            "Live preview. Take a snapshot to detect the board."
        )
        self._detection_status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._instructions = QLabel(
            "Keep the entire board visible. Move one piece at a time, then "
            "remove your hand. Press Esc or Q to exit."
        )

        self._snapshot_button = QAction("Take snapshot", self)
        self._snapshot_button.triggered.connect(self._take_snapshot)
        self._resume_button = QAction("Resume live camera", self)
        self._resume_button.triggered.connect(self._resume_live_camera)
        self._resume_button.setEnabled(False)
        self._live_preview_action = QAction("Show live preview", self)
        self._live_preview_action.setCheckable(True)
        self._live_preview_action.setChecked(
            _stored_boolean(
                self._settings.value(_LIVE_PREVIEW_SETTING, False),
                False,
            )
        )
        self._live_preview_action.toggled.connect(
            self._live_preview_preference_changed
        )
        if not self._live_preview_action.isChecked():
            self._preview.setText(_LIVE_PREVIEW_OFF_TEXT)
        self._save_diagnostics = QCheckBox("Save diagnostic snapshots")
        self._save_diagnostics.setChecked(
            _stored_boolean(
                self._settings.value(_SAVE_DIAGNOSTICS_SETTING, True),
                True,
            )
        )
        self._save_diagnostics.toggled.connect(
            self._save_diagnostics_preference_changed
        )
        self._reconcile_button = QAction("Reconcile physical board", self)
        self._reconcile_button.triggered.connect(
            self._toggle_physical_reconciliation
        )
        self._reconcile_button.setToolTip(
            "Temporarily unavailable while reconciliation is under "
            "development."
        )
        self._reconcile_button.setEnabled(False)
        self._lichess_connection_button = QPushButton(
            "Connect",
            self,
        )
        self._lichess_connection_button.clicked.connect(
            self._toggle_lichess_connection
        )
        self._lichess_takeback_button = QToolButton(self)
        _configure_lichess_control_button(
            self._lichess_takeback_button,
            "↶",
            "Request takeback",
            "Request takeback (not implemented)",
            enabled=False,
        )
        self._lichess_draw_button = QToolButton(self)
        _configure_lichess_control_button(
            self._lichess_draw_button,
            "½",
            "Offer draw",
            "Offer draw",
            enabled=False,
        )
        self._lichess_draw_button.clicked.connect(self._offer_lichess_draw)
        self._lichess_accept_draw_button = QToolButton(self)
        _configure_lichess_control_button(
            self._lichess_accept_draw_button,
            "✓",
            "Accept draw offer",
            "Accept draw offer",
            enabled=False,
        )
        self._lichess_accept_draw_button.setVisible(False)
        self._lichess_accept_draw_button.clicked.connect(
            self._accept_lichess_draw
        )
        self._lichess_decline_draw_button = QToolButton(self)
        _configure_lichess_control_button(
            self._lichess_decline_draw_button,
            "✕",
            "Decline draw offer",
            "Decline draw offer",
            enabled=False,
        )
        self._lichess_decline_draw_button.setVisible(False)
        self._lichess_decline_draw_button.clicked.connect(
            self._decline_lichess_draw
        )
        self._lichess_resign_button = QToolButton(self)
        _configure_lichess_control_button(
            self._lichess_resign_button,
            "⚑",
            "Resign game",
            "Resign game",
            enabled=False,
        )
        self._lichess_resign_button.clicked.connect(
            self._confirm_lichess_resignation
        )
        self._lichess_abort_button = QToolButton(self)
        _configure_lichess_control_button(
            self._lichess_abort_button,
            "×",
            "Abort game",
            "Abort game",
            enabled=False,
        )
        self._lichess_abort_button.clicked.connect(
            self._confirm_lichess_abort
        )
        self._start_new_lichess_game_button = QPushButton(
            "Start new Lichess game", self
        )
        self._start_new_lichess_game_button.clicked.connect(
            self._start_new_lichess_game
        )
        self._lichess_game_selector = QComboBox()
        self._lichess_game_selector.setMaximumWidth(520)
        self._lichess_game_selector.addItem(
            "Waiting for ongoing games...",
            None,
        )
        self._lichess_game_selector.setEnabled(False)
        self._lichess_game_selector.currentIndexChanged.connect(
            self._lichess_game_selection_changed
        )
        self._screens = list(QGuiApplication.screens())
        self._projector_selector = QComboBox()
        self._projector_selector.setMaximumWidth(360)
        primary_screen = QGuiApplication.primaryScreen()
        for screen in self._screens:
            self._projector_selector.addItem(
                self._projector_screen_label(screen, primary_screen)
            )
        saved_screen_name = str(
            self._settings.value(_PROJECTOR_SETTING, "")
        )
        projector_index = self._default_projector_index(
            self._screens,
            saved_screen_name,
        )
        self._projector_selector.setCurrentIndex(projector_index)

        self._open_projector_button = QAction(
            "Open projector black",
            self,
        )
        self._open_projector_button.triggered.connect(self._black_projector)
        self._focus_pattern_button = QAction("Show focus pattern", self)
        self._focus_pattern_button.triggered.connect(
            self._show_focus_pattern
        )
        self._black_projector_button = QAction("Black projector", self)
        self._black_projector_button.triggered.connect(
            self._black_projector
        )
        self._close_projector_button = QAction("Close projector", self)
        self._close_projector_button.triggered.connect(
            self._close_projector
        )

        self._show_grid_button = QAction("Project 8x8 grid", self)
        self._show_grid_button.triggered.connect(self._show_calibrated_grid)
        self._show_grid_button.setEnabled(False)
        self._show_squares_button = QAction(
            "Project all 64 squares",
            self,
        )
        self._show_squares_button.triggered.connect(
            self._show_calibrated_squares
        )
        self._show_squares_button.setEnabled(False)
        self._create_application_menus()

        self._calibration_progress = QProgressBar()
        self._calibration_progress.setRange(0, 1)
        self._calibration_progress.setValue(0)
        self._calibration_progress.setVisible(False)

        self._camera_calibration_indicator = QLabel()
        self._projector_calibration_indicator = QLabel()
        self._set_calibration_indicator(
            self._camera_calibration_indicator,
            "Camera calibration",
            "unknown",
        )
        self._set_calibration_indicator(
            self._projector_calibration_indicator,
            "Projector calibration",
            "unknown",
        )
        calibration_indicator_layout = QHBoxLayout()
        calibration_indicator_layout.addWidget(
            self._camera_calibration_indicator
        )
        calibration_indicator_layout.addWidget(
            self._projector_calibration_indicator
        )
        calibration_indicator_layout.addStretch()

        self._projector_status = QLabel(
            "Projector closed. Open it black before showing the square."
        )
        self._projector_status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._alignment_status = QLabel("Alignment monitor inactive.")
        self._alignment_status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._occupancy_status = QLabel(
            "Occupancy unavailable: projector/camera calibration is not verified."
        )
        self._occupancy_status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._piece_status = QLabel(
            "Piece position restored from the previous session."
            if self._piece_synchronizer.initialized
            else "Piece position is not synchronized."
        )
        self._piece_status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._lichess_status = QLabel(
            f"Lichess disconnected. "
            f"{_lichess_token_configuration_message()}"
        )
        self._lichess_status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._lichess_sync_status = QLabel(
            "Lichess physical synchronization is inactive."
        )
        self._lichess_browser_status = QLabel(
            "Lichess browser opens when a game is selected."
        )
        self._browser_clock_status = QLabel("Lichess clocks: estimated.")
        self._lichess_sync_status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        for status_label in (
            self._camera_status,
            self._detection_status,
            self._projector_status,
            self._alignment_status,
            self._occupancy_status,
            self._piece_status,
            self._lichess_status,
            self._lichess_sync_status,
            self._lichess_browser_status,
            self._browser_clock_status,
            self._instructions,
        ):
            status_label.setWordWrap(True)

        camera_panel = QGroupBox("Camera")
        camera_panel_layout = QVBoxLayout()
        camera_panel_layout.addWidget(self._preview)
        camera_panel.setLayout(camera_panel_layout)

        physical_panel = QGroupBox("Physical position")
        physical_panel_layout = QHBoxLayout()
        physical_panel_layout.addWidget(self._board_widget)
        move_history_panel = QWidget()
        move_history_layout = QVBoxLayout()
        move_history_layout.setContentsMargins(0, 0, 0, 0)
        move_history_header = QHBoxLayout()
        move_history_header.addWidget(QLabel("Moves"))
        move_history_header.addStretch(1)
        move_history_header.addWidget(self._move_history_continuous)
        move_history_layout.addLayout(move_history_header)
        move_history_layout.addWidget(self._move_history)
        move_history_panel.setLayout(move_history_layout)
        physical_panel_layout.addWidget(move_history_panel, 1)
        physical_panel.setLayout(physical_panel_layout)

        self._lichess_black_player = QLabel("Black: --")
        self._lichess_black_clock = QLabel("Black clock: --:--")
        self._lichess_white_player = QLabel("White: --")
        self._lichess_white_clock = QLabel("White clock: --:--")
        self._lichess_game_information_status = QLabel(
            "No active Lichess game information."
        )
        for label in (
            self._lichess_black_player,
            self._lichess_black_clock,
            self._lichess_white_player,
            self._lichess_white_clock,
            self._lichess_game_information_status,
        ):
            label.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
        self._lichess_game_information_status.setWordWrap(True)

        self._lichess_top_player_layout = QHBoxLayout()
        self._lichess_bottom_player_layout = QHBoxLayout()
        CameraWindow._arrange_lichess_player_rows(self)
        lichess_controls_layout = QHBoxLayout()
        lichess_controls_layout.addStretch(1)
        lichess_controls_layout.addWidget(self._lichess_takeback_button)
        lichess_controls_layout.addWidget(self._lichess_draw_button)
        lichess_controls_layout.addWidget(
            self._lichess_accept_draw_button
        )
        lichess_controls_layout.addWidget(
            self._lichess_decline_draw_button
        )
        lichess_controls_layout.addWidget(self._lichess_abort_button)
        lichess_controls_layout.addWidget(self._lichess_resign_button)
        lichess_controls_layout.addStretch(1)

        lichess_panel = QGroupBox("Lichess position")
        _set_readable_interaction_font(lichess_panel)
        lichess_panel_layout = QVBoxLayout()
        lichess_panel_layout.addLayout(self._lichess_top_player_layout)
        lichess_panel_layout.addWidget(self._lichess_board_widget)
        lichess_panel_layout.addLayout(self._lichess_bottom_player_layout)
        lichess_panel_layout.addWidget(
            self._lichess_game_information_status
        )
        lichess_panel_layout.addLayout(lichess_controls_layout)
        lichess_panel.setLayout(lichess_panel_layout)
        lichess_panel.setParent(self)
        lichess_panel.hide()

        interaction_content = QWidget()
        _set_readable_interaction_font(interaction_content)
        interaction_layout = QVBoxLayout()
        interaction_layout.addLayout(camera_layout)
        interaction_layout.addWidget(self._start_new_lichess_game_button)
        interaction_layout.addWidget(self._offline_clock_panel)
        interaction_layout.addWidget(self._calibration_progress)
        interaction_layout.addLayout(calibration_indicator_layout)
        interaction_layout.addWidget(self._camera_status)
        interaction_layout.addWidget(self._detection_status)
        interaction_layout.addWidget(self._projector_status)
        interaction_layout.addWidget(self._alignment_status)
        interaction_layout.addWidget(self._occupancy_status)
        interaction_layout.addWidget(self._piece_status)
        interaction_layout.addWidget(self._lichess_status)
        interaction_layout.addWidget(self._lichess_sync_status)
        interaction_layout.addWidget(self._lichess_browser_status)
        interaction_layout.addWidget(self._browser_clock_status)
        interaction_layout.addWidget(self._instructions)
        interaction_layout.addStretch(1)
        interaction_content.setLayout(interaction_layout)

        interaction_scroll = QScrollArea()
        interaction_scroll.setWidgetResizable(True)
        interaction_scroll.setWidget(interaction_content)
        interaction_panel = QGroupBox("Interaction")
        interaction_panel_layout = QVBoxLayout()
        interaction_panel_layout.addWidget(interaction_scroll)
        interaction_panel.setLayout(interaction_panel_layout)

        self._camera_panel = camera_panel
        self._physical_panel = physical_panel
        self._top_stack = QStackedWidget()
        self._top_stack.addWidget(physical_panel)
        self._top_stack.addWidget(camera_panel)
        self._preview.setMinimumSize(240, 180)
        self._lichess_layout_active = False
        self._pre_lichess_geometry: QByteArray | None = None

        layout = QVBoxLayout()
        layout.addWidget(self._top_stack, 2)
        layout.addWidget(interaction_panel, 3)
        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

        self.setWindowTitle("Chessboard Camera Detection")
        self.resize(1500, 900)
        _restore_window_placement(self, self._settings)
        self._projector_selector.currentIndexChanged.connect(
            self._projector_selection_changed
        )
        application = QGuiApplication.instance()
        if isinstance(application, QGuiApplication):
            application.screenAdded.connect(
                self._available_screens_changed
            )
            application.screenRemoved.connect(
                self._available_screens_changed
            )
        self._camera_selector.currentIndexChanged.connect(
            self._camera_selection_changed
        )
        self._media_devices.videoInputsChanged.connect(
            self._camera_devices_changed
        )
        self._exclusive_board_diagnostic_active = False
        self._occupancy_timer = QTimer(self)
        self._occupancy_timer.setInterval(100)
        self._occupancy_timer.timeout.connect(self._refresh_lichess_layout)
        self._occupancy_timer.start()
        self._live_preview_timer = QTimer(self)
        self._live_preview_timer.setInterval(
            _LIVE_PREVIEW_INTERVAL_MILLISECONDS
        )
        self._live_preview_timer.timeout.connect(
            self._refresh_live_preview
        )
        self._live_preview_timer.start()
        self._lichess_clock_timer = QTimer(self)
        self._lichess_clock_timer.setInterval(250)
        self._lichess_clock_timer.timeout.connect(
            self._refresh_lichess_clock_display
        )
        self._lichess_clock_timer.timeout.connect(
            self._refresh_offline_clock_display
        )
        self._lichess_clock_timer.start()
        self._refresh_offline_clock_display()
        QTimer.singleShot(0, self._open_startup_projector)
        QTimer.singleShot(0, self._fit_physical_board_width)
        if selected_index is None:
            self._wait_for_external_camera()
        else:
            self._start_camera(selected_index)
        self._record_runtime_diagnostic(
            "application-started",
            "Chessboard camera application started.",
        )
        self._report_pending_startup_offline_recovery()

    def _create_application_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        self._settings_action = file_menu.addAction("Settings...")
        self._settings_action.triggered.connect(self._show_settings_dialog)
        file_menu.addSeparator()
        exit_action = file_menu.addAction("Exit")
        exit_action.triggered.connect(self.close)

        camera_menu = self.menuBar().addMenu("&Camera")
        camera_menu.addAction(self._snapshot_button)
        camera_menu.addAction(self._resume_button)
        camera_menu.addAction(self._live_preview_action)
        camera_menu.addSeparator()
        camera_menu.addAction(self._reconcile_button)

        self._game_menu = self.menuBar().addMenu("&Game")
        self._game_menu.addAction("Resync to Lichess", self._request_lichess_resync)
        self._offline_mode_action = self._game_menu.addAction(
            "Offline legal game"
        )
        self._offline_mode_action.setCheckable(True)
        self._offline_mode_action.triggered.connect(
            lambda: self._game_mode_selector.setCurrentIndex(1)
        )
        confirm_board = self._game_menu.addAction("Confirm physical board matches")
        confirm_board.setToolTip("Use only after checking that every physical piece matches the UI.")
        confirm_board.setEnabled(False)
        confirm_board.triggered.connect(self._request_offline_board_confirmation)
        self._game_menu.aboutToShow.connect(
            lambda: confirm_board.setEnabled(CameraWindow._can_confirm_offline_board(self))
        )
        self._game_menu.addSeparator()
        connection_action = self._game_menu.addAction("Connect / Disconnect")
        connection_action.triggered.connect(
            self._lichess_connection_button.click
        )
        browser_action = self._game_menu.addAction(
            "Open selected game in browser"
        )
        browser_action.triggered.connect(self._open_selected_lichess_browser)
        self._game_menu.addSeparator()
        self._lichess_game_actions: list[QAction] = []
        self._lichess_game_action_group = QActionGroup(self)
        self._lichess_game_action_group.setExclusive(True)
        self._rebuild_lichess_games_menu()

        projector_menu = self.menuBar().addMenu("&Projector")
        projector_menu.addAction(self._open_projector_button)
        projector_menu.addAction(self._focus_pattern_button)
        projector_menu.addAction(self._black_projector_button)
        projector_menu.addAction(self._close_projector_button)
        projector_menu.addSeparator()
        projector_menu.addAction(self._show_grid_button)
        projector_menu.addAction(self._show_squares_button)

        diagnostics_menu = self.menuBar().addMenu("&Diagnostics")
        self._capture_raw_frame_action = diagnostics_menu.addAction(
            "Capture raw camera frame"
        )
        self._capture_raw_frame_action.triggered.connect(
            self._capture_raw_camera_frame
        )
        self._occupancy_only_action = diagnostics_menu.addAction(
            "Show physical occupancy only"
        )
        self._occupancy_only_action.setCheckable(True)
        self._occupancy_only_action.toggled.connect(
            self._board_widget.set_occupancy_only
        )
        diagnostics_menu.addAction(
            "Reset obstruction baseline", self._request_obstruction_baseline_reset,
        )
        self._vision_tools = install_vision_tools(self)
        self._sync_game_mode_actions()

    def _refresh_lichess_layout(self) -> None:
        game = self._latest_lichess_game
        selected_game_id = self._lichess_game_selector.currentData()
        same_game_connected = (
            self._lichess_worker is not None
            and not self._lichess_disconnect_requested
            and game is not None
            and game.game_id == self._lichess_game_id
        )
        live = (
            same_game_connected
            and game is not None
            and CameraWindow._lichess_game_is_selected(
                self,
                game.game_id,
                selected_game_id=selected_game_id,
            )
            and not _can_start_new_lichess_game(game.state)
        )
        showing_timeout = (
            same_game_connected
            and game is not None
            and selected_game_id in (None, game.game_id)
            and game.state.status == "outoftime"
            and game.state.result != "*"
        )
        reader = getattr(self, "_browser_clock_reader", None)
        if reader is not None and (
            not live or game is None or reader.game_id != game.game_id
        ):
            reader.stop()
            self._browser_clock_reader = None
            self._browser_clock_status.setText("Lichess clocks: browser reading inactive.")
        split_layout = live or showing_timeout
        if split_layout != self._lichess_layout_active:
            CameraWindow._set_lichess_layout(self, split_layout)
        CameraWindow._refresh_top_pane(self)
        if live:
            if (
                game is not None
                and game.game_id not in self._lichess_browser_attempted_games
            ):
                self._lichess_browser_attempted_games.add(game.game_id)
                self._open_selected_lichess_browser()

    def _lichess_game_is_selected(
        self,
        game_id: str,
        *,
        selected_game_id: object | None = None,
    ) -> bool:
        selected = (
                self._lichess_game_selector.currentData()
                if selected_game_id is None
                else selected_game_id
        )
        return selected == game_id or (
                selected is None
                and self._lichess_game_id == game_id
                and self._preferred_lichess_game_id == game_id
        )

    def _open_selected_lichess_browser(self) -> None:
        game = self._latest_lichess_game
        if (
            self._lichess_worker is None
            or self._lichess_disconnect_requested
            or game is None
            or game.game_id != self._lichess_game_id
            or not CameraWindow._lichess_game_is_selected(
                self,
                game.game_id,
            )
            or _can_start_new_lichess_game(game.state)
        ):
            self._lichess_browser_status.setText(
                "Select an active Lichess game before opening the browser."
            )
            return
        def placement_completed(error: str | None, hwnd: int | None) -> None:
            if error is None:
                self._lichess_browser_status.setText(
                    "Lichess browser positioned on the right."
                )
                if (
                    hwnd is not None
                    and self._lichess_game_id == game.game_id
                    and self._lichess_player_color in ("white", "black")
                    and CameraWindow._lichess_game_is_selected(
                        self,
                        game.game_id,
                    )
                    and not self._lichess_disconnect_requested
                ):
                    if self._browser_clock_reader is not None:
                        self._browser_clock_reader.stop()
                    self._browser_clock_reader = BrowserClockReader(
                        hwnd, game.game_id, self._lichess_player_color
                    )
                return
            message = (
                f"Lichess browser could not be positioned: {error} "
                "Use Game > Lichess > Open selected game in browser to retry."
            )
            self._lichess_browser_status.setText(message)
            self._record_runtime_diagnostic(
                "lichess-browser-open-failed",
                message,
            )

        try:
            open_lichess_game(game.game_id, self, placement_completed)
        except LichessBrowserError as error:
            placement_completed(str(error), None)
            return
        self._lichess_browser_status.setText(
            "Opening and positioning the Lichess browser window..."
        )

    def _set_lichess_layout(self, active: bool) -> None:
        if active == self._lichess_layout_active:
            return
        if active:
            screen = self.screen()
            if screen is None:
                raise RuntimeError("Cannot arrange Lichess layout without a screen.")
            _save_window_placement(self, self._settings)
            self._pre_lichess_geometry = self.saveGeometry()
            if self.isMaximized():
                self.showNormal()
            available = screen.availableGeometry()
            client = self.geometry()
            frame = self.frameGeometry()
            self.setGeometry(
                available.x() + client.x() - frame.x(),
                available.y() + client.y() - frame.y(),
                available.width() // 2 - (frame.width() - client.width()),
                available.height() - (frame.height() - client.height()),
            )
        else:
            if self._pre_lichess_geometry is not None:
                self.restoreGeometry(self._pre_lichess_geometry)
                self._pre_lichess_geometry = None
        self._lichess_layout_active = active

    def _sync_game_mode_actions(self) -> None:
        diagnostic = self._game_mode_selector.currentData() == "diagnostic"
        self._offline_mode_action.setChecked(not diagnostic)
        CameraWindow._refresh_board_interaction(self)

    def _refresh_board_interaction(self) -> None:
        self._board_widget.setEnabled(
            not self._calibrator.active
            and (self._game_mode == "offline-game" or self._calibration_result is not None)
        )

    def _rebuild_lichess_games_menu(self) -> None:
        for action in self._lichess_game_actions:
            self._game_menu.removeAction(action)
            action.deleteLater()
        self._lichess_game_actions.clear()
        self._lichess_game_action_group = QActionGroup(self)
        self._lichess_game_action_group.setExclusive(True)
        current_game_id = self._lichess_game_selector.currentData()
        for index in range(self._lichess_game_selector.count()):
            label = self._lichess_game_selector.itemText(index)
            game_id = self._lichess_game_selector.itemData(index)
            action = self._game_menu.addAction(label)
            self._lichess_game_actions.append(action)
            if not isinstance(game_id, str):
                action.setEnabled(False)
                continue
            action.setCheckable(True)
            action.setChecked(game_id == current_game_id)
            action.triggered.connect(
                lambda _checked=False, selected=game_id: (
                    self._select_lichess_game_from_menu(selected)
                )
            )
            self._lichess_game_action_group.addAction(action)

    def _select_lichess_game_from_menu(self, game_id: str) -> None:
        index = self._lichess_game_selector.findData(game_id)
        if index >= 0:
            self._lichess_game_selector.setCurrentIndex(index)
        self._rebuild_lichess_games_menu()

    def _show_settings_dialog(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Settings")
        dialog.setModal(True)
        tabs = QTabWidget(dialog)

        devices_tab = QWidget()
        devices_layout = QFormLayout()
        camera_selector = QComboBox()
        camera_options, camera_index = _persistent_choice_options(
            tuple(
                (
                    device.description(),
                    self._device_key(device),
                )
                for device in self._devices
            ),
            str(self._settings.value(_CAMERA_SETTING, "")),
            str(self._settings.value(_CAMERA_NAME_SETTING, "")),
        )
        for label, identity in camera_options:
            camera_selector.addItem(label, identity)
        camera_selector.setCurrentIndex(camera_index)

        projector_selector = QComboBox()

        def refresh_projector_selector(
            _screen: QScreen | None = None,
        ) -> None:
            selected_identity = projector_selector.currentData()
            selected_label = projector_selector.currentText()
            self._refresh_projector_screens(
                list(QGuiApplication.screens())
            )
            remembered_id = (
                selected_identity
                if isinstance(selected_identity, str)
                else str(self._settings.value(_PROJECTOR_SETTING, ""))
            )
            remembered_label = (
                selected_label.removesuffix(" (unavailable)")
                if isinstance(selected_identity, str)
                else str(
                    self._settings.value(_PROJECTOR_LABEL_SETTING, "")
                )
            )
            primary_screen = QGuiApplication.primaryScreen()
            projector_options, projector_index = (
                _persistent_choice_options(
                    tuple(
                        (
                            CameraWindow._projector_screen_label(
                                screen,
                                primary_screen,
                            ),
                            screen.name(),
                        )
                        for screen in self._screens
                    ),
                    remembered_id,
                    remembered_label,
                )
            )
            projector_selector.blockSignals(True)
            projector_selector.clear()
            for label, identity in projector_options:
                projector_selector.addItem(label, identity)
            projector_selector.setCurrentIndex(projector_index)
            projector_selector.blockSignals(False)

        refresh_projector_selector()
        devices_layout.addRow("Camera:", camera_selector)
        devices_layout.addRow("Projector display:", projector_selector)
        devices_tab.setLayout(devices_layout)
        tabs.addTab(devices_tab, "Devices")

        diagnostics_tab = QWidget()
        diagnostics_layout = QVBoxLayout()
        save_diagnostics = QCheckBox("Save diagnostic snapshots")
        save_diagnostics.setChecked(self._save_diagnostics.isChecked())
        diagnostics_layout.addWidget(save_diagnostics)
        diagnostics_layout.addStretch(1)
        diagnostics_tab.setLayout(diagnostics_layout)
        tabs.addTab(diagnostics_tab, "Diagnostics")

        projector_tab = QWidget()
        projector_layout = QFormLayout()
        board_illumination = QSpinBox()
        board_illumination.setObjectName("boardIlluminationPercent")
        board_illumination.setRange(0, 100)
        board_illumination.setSuffix("%")
        board_illumination.setValue(
            getattr(self, "_board_illumination_percent", 20)
        )
        projector_layout.addRow(
            "Board illumination:",
            board_illumination,
        )
        clock_offset = QSpinBox()
        clock_offset.setObjectName("projectorClockOffsetPercent")
        clock_offset.setRange(0, MAX_CLOCK_OFFSET_PERCENT)
        clock_offset.setSuffix("% of a square")
        clock_offset.setToolTip("Extra distance outward from the default clock position.")
        clock_offset.setValue(self._projector_window.clock_offset_percent)
        projector_layout.addRow("Extra clock offset:", clock_offset)
        show_last_move = QCheckBox("Show last move above projected clock")
        show_last_move.setObjectName("showProjectedLastMove")
        show_last_move.setChecked(self._projector_window.show_last_move)
        projector_layout.addRow(show_last_move)
        projector_tab.setLayout(projector_layout)
        tabs.addTab(projector_tab, "Projector")

        chess_tab = QWidget()
        chess_layout = QFormLayout()

        def add_approved_models(
            selector: QComboBox, families: dict[str, str], root: Path,
            open_run: Callable[[Path], BoardRun | obstruction_library.ObstructionRun],
            recipe_label: Callable[[str], str], active_choice: str, active_path: str,
        ) -> str:
            unavailable = []
            selected = active_choice
            directories = (
                path.parent for family in families for path in (root / family).glob("*/run.json")
            )
            for directory in sorted(directories, key=lambda path: path.name, reverse=True):
                try:
                    run = open_run(directory)
                    approval = run_approval(directory, run.artifact)
                except (OSError, ValueError) as error:
                    unavailable.append(f"{directory.name}: {error}")
                    continue
                if approval is None:
                    continue
                key = approval_key(directory)
                selector.addItem(f"{recipe_label(run.candidate)} ({directory.name})", key)
                if active_choice == directory.parent.name and active_path == str(approval.artifact):
                    selected = key
            if unavailable:
                selector.setToolTip("\n".join(unavailable))
            selector.setPlaceholderText("Current selection is not available as an approved option")
            selector.setCurrentIndex(selector.findData(selected))
            return selected

        model_selector = QComboBox()
        model_selector.setObjectName("boardRecognitionModel")
        model_selector.addItem("Existing default", "")
        active_model_path = getattr(self, "_board_model_path", "")
        active_board_selection = getattr(self, "_board_model_selection", "")
        initial_board_choice = add_approved_models(
            model_selector, FAMILIES, self._board_library_root(), BoardRun.open, board_recipe_label,
            active_board_selection or active_model_path, active_model_path,
        )
        chess_layout.addRow("Board Recognition model:", model_selector)
        if active_board_selection:
            chess_layout.addRow("Loaded run:", QLabel(Path(active_model_path).parent.parent.name if active_model_path else "Default"))
        obstruction_selector = QComboBox()
        obstruction_selector.setObjectName("obstructionRecognitionModel")
        obstruction_selector.addItem("Board-edge motion (legacy)", "")
        active_obstruction_path = getattr(self, "_obstruction_model_path", "")
        active_obstruction_selection = getattr(self, "_obstruction_model_selection", "")
        initial_obstruction_choice = add_approved_models(
            obstruction_selector, obstruction_library.FAMILIES, self._obstruction_library_root(),
            obstruction_library.ObstructionRun.open, obstruction_recipe_label,
            active_obstruction_selection or active_obstruction_path, active_obstruction_path,
        )
        chess_layout.addRow("Obstruction recognition model:", obstruction_selector)
        if active_obstruction_selection:
            loaded = Path(active_obstruction_path).parent.parent.name if active_obstruction_path else "Unavailable"
            chess_layout.addRow("Loaded obstruction run:", QLabel(loaded))
        promotion_mode = QComboBox()
        promotion_mode.addItem("Auto-queen", "auto-queen")
        promotion_mode.addItem(
            "Select promoted piece",
            "select-promoted-piece",
        )
        promotion_index = promotion_mode.findData(self._promotion_mode)
        promotion_mode.setCurrentIndex(max(0, promotion_index))
        chess_layout.addRow("Promotion:", promotion_mode)
        project_turn_indicator = QCheckBox(
            "Project turn indicator beside the board"
        )
        project_turn_indicator.setChecked(self._project_turn_indicator)
        chess_layout.addRow(project_turn_indicator)
        current_offline_clock_enabled = getattr(
            self, "_offline_clock_enabled", False
        )
        current_offline_clock_initial_minutes = getattr(
            self, "_offline_clock_initial_minutes", 10
        )
        current_offline_clock_increment_seconds = getattr(
            self, "_offline_clock_increment_seconds", 0
        )
        offline_clock_enabled = QCheckBox("Enable clock for Offline games")
        offline_clock_enabled.setChecked(current_offline_clock_enabled)
        chess_layout.addRow(offline_clock_enabled)
        offline_clock_initial_minutes = QSpinBox()
        offline_clock_initial_minutes.setRange(1, 180)
        offline_clock_initial_minutes.setSuffix(" min")
        offline_clock_initial_minutes.setValue(
            current_offline_clock_initial_minutes
        )
        chess_layout.addRow(
            "Offline initial time:",
            offline_clock_initial_minutes,
        )
        offline_clock_increment_seconds = QSpinBox()
        offline_clock_increment_seconds.setRange(0, 60)
        offline_clock_increment_seconds.setSuffix(" sec")
        offline_clock_increment_seconds.setValue(
            current_offline_clock_increment_seconds
        )
        chess_layout.addRow(
            "Offline increment:",
            offline_clock_increment_seconds,
        )
        chess_tab.setLayout(chess_layout)
        tabs.addTab(chess_tab, "Chess")

        lichess_tab = QWidget()
        lichess_layout = QVBoxLayout()
        lichess_layout.addWidget(
            QLabel(
                f"{_lichess_token_configuration_message()} Authentication "
                "continues to use the environment value. The token is not "
                "displayed or stored in application settings."
            )
        )
        ai_defaults = QGroupBox("New AI game defaults")
        ai_defaults_layout = QFormLayout()
        ai_level = QSpinBox()
        ai_level.setRange(1, 8)
        ai_level.setValue(
            min(
                8,
                max(
                    1,
                    _stored_integer(
                        self._settings.value(
                            _LICHESS_AI_LEVEL_SETTING,
                            4,
                        ),
                        4,
                    ),
                ),
            )
        )
        ai_color = QComboBox()
        for label, value in (
            ("White", "white"),
            ("Black", "black"),
            ("Random", "random"),
        ):
            ai_color.addItem(label, value)
        stored_ai_color = str(
            self._settings.value(_LICHESS_AI_COLOR_SETTING, "white")
        )
        ai_color_index = ai_color.findData(stored_ai_color)
        ai_color.setCurrentIndex(max(0, ai_color_index))
        (
            stored_ai_clock_enabled,
            stored_ai_clock_limit,
            stored_ai_clock_increment,
        ) = _stored_lichess_ai_clock(self._settings)
        ai_clock_enabled = QCheckBox("Use a clock")
        ai_clock_enabled.setChecked(stored_ai_clock_enabled)
        ai_clock_limit = QComboBox()
        ai_clock_limit.setObjectName("lichessDefaultClockLimit")
        for seconds in _LICHESS_CLOCK_LIMITS_SECONDS:
            ai_clock_limit.addItem(
                _lichess_clock_limit_label(seconds), seconds
            )
        ai_clock_limit.setCurrentIndex(
            ai_clock_limit.findData(stored_ai_clock_limit)
        )
        ai_clock_increment = QComboBox()
        ai_clock_increment.setObjectName("lichessDefaultClockIncrement")
        _populate_lichess_increment_choices(
            ai_clock_limit,
            ai_clock_increment,
            stored_ai_clock_increment,
        )
        ai_clock_limit.currentIndexChanged.connect(
            lambda _index: _populate_lichess_increment_choices(
                ai_clock_limit,
                ai_clock_increment,
                cast(int, ai_clock_increment.currentData()),
            )
        )
        ai_clock_enabled.toggled.connect(ai_clock_limit.setEnabled)
        ai_clock_enabled.toggled.connect(ai_clock_increment.setEnabled)
        ai_clock_limit.setEnabled(stored_ai_clock_enabled)
        ai_clock_increment.setEnabled(stored_ai_clock_enabled)
        ai_defaults_layout.addRow("AI level:", ai_level)
        ai_defaults_layout.addRow("Your color:", ai_color)
        ai_defaults_layout.addRow(ai_clock_enabled)
        ai_defaults_layout.addRow("Initial time:", ai_clock_limit)
        ai_defaults_layout.addRow("Increment:", ai_clock_increment)
        ai_defaults.setLayout(ai_defaults_layout)
        lichess_layout.addWidget(ai_defaults)
        lichess_layout.addStretch(1)
        lichess_tab.setLayout(lichess_layout)
        tabs.addTab(lichess_tab, "Lichess")

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.Apply
        )

        def apply_values() -> bool:
            model_choice = model_selector.currentData()
            current_selection = getattr(self, "_board_model_selection", "")
            current_choice = (
                initial_board_choice if current_selection and current_selection == active_board_selection
                else current_selection or getattr(self, "_board_model_path", "")
            )
            if model_choice is not None and model_choice != current_choice:
                try:
                    if model_choice:
                        approval = approved_model(self._board_library_root(), model_choice)
                        self._select_board_recognition_model(str(approval.artifact), approval.digest, selection=model_choice)
                    else:
                        self._select_board_recognition_model("", "")
                except (OSError, ValueError) as error:
                    _show_message(self, "Board Recognition model", str(error))
                    return False
            selected_obstruction = obstruction_selector.currentData()
            current_selection = getattr(self, "_obstruction_model_selection", "")
            current_obstruction = (
                initial_obstruction_choice if current_selection and current_selection == active_obstruction_selection
                else current_selection or getattr(self, "_obstruction_model_path", "")
            )
            if selected_obstruction is not None and selected_obstruction != current_obstruction:
                try:
                    if selected_obstruction:
                        approval = obstruction_library.approved_model(self._obstruction_library_root(), selected_obstruction)
                        self._select_obstruction_model(
                            str(approval.artifact), approval.digest, selection=selected_obstruction,
                        )
                    else:
                        self._select_obstruction_model("", "")
                except (OSError, ValueError) as error:
                    _show_message(self, "Obstruction recognition model", str(error))
                    return False
            selected_camera = camera_selector.currentData()
            camera_keys = [
                self._device_key(device) for device in self._devices
            ]
            if (
                isinstance(selected_camera, str)
                and selected_camera in camera_keys
            ):
                self._camera_selector.setCurrentIndex(
                    camera_keys.index(selected_camera)
                )
            selected_projector = projector_selector.currentData()
            projector_names = [screen.name() for screen in self._screens]
            if (
                isinstance(selected_projector, str)
                and selected_projector in projector_names
            ):
                self._projector_selector.setCurrentIndex(
                    projector_names.index(selected_projector)
                )
            self._save_diagnostics.setChecked(
                save_diagnostics.isChecked()
            )
            selected_promotion_mode = promotion_mode.currentData()
            if not isinstance(selected_promotion_mode, str):
                raise RuntimeError("Promotion mode has no stored identity.")
            self._set_promotion_mode(selected_promotion_mode)
            self._set_project_turn_indicator(
                project_turn_indicator.isChecked()
            )
            if board_illumination.value() != getattr(
                self,
                "_board_illumination_percent",
                20,
            ):
                self._set_board_illumination_percent(
                    board_illumination.value()
                )
            if clock_offset.value() != self._projector_window.clock_offset_percent:
                self._projector_window.set_clock_offset_percent(clock_offset.value())
                self._settings.setValue(_CLOCK_OFFSET_SETTING, clock_offset.value())
            self._projector_window.set_show_last_move(show_last_move.isChecked())
            self._settings.setValue(_SHOW_PROJECTED_LAST_MOVE_SETTING, show_last_move.isChecked())
            offline_clock_values = (
                offline_clock_enabled.isChecked(),
                offline_clock_initial_minutes.value(),
                offline_clock_increment_seconds.value(),
            )
            if offline_clock_values != (
                current_offline_clock_enabled,
                current_offline_clock_initial_minutes,
                current_offline_clock_increment_seconds,
            ):
                self._configure_offline_clock(*offline_clock_values)
            selected_ai_color = ai_color.currentData()
            if not isinstance(selected_ai_color, str):
                raise RuntimeError("AI color has no stored identity.")
            _save_lichess_ai_defaults(
                self._settings,
                ai_level.value(),
                selected_ai_color,
                ai_clock_enabled.isChecked(),
                cast(int, ai_clock_limit.currentData()),
                cast(int, ai_clock_increment.currentData()),
            )
            return True

        def accept_values() -> None:
            if apply_values():
                dialog.accept()

        buttons.accepted.connect(accept_values)
        buttons.rejected.connect(dialog.reject)
        apply_button = buttons.button(
            QDialogButtonBox.StandardButton.Apply
        )
        if apply_button is None:
            raise RuntimeError("Settings dialog has no Apply button.")
        apply_button.clicked.connect(apply_values)

        layout = QVBoxLayout()
        layout.addWidget(tabs)
        layout.addWidget(buttons)
        dialog.setLayout(layout)
        dialog.resize(520, 320)
        application = QGuiApplication.instance()
        if isinstance(application, QGuiApplication):
            application.screenAdded.connect(refresh_projector_selector)
            application.screenRemoved.connect(refresh_projector_selector)
        try:
            dialog.exec()
        finally:
            if isinstance(application, QGuiApplication):
                application.screenAdded.disconnect(
                    refresh_projector_selector
                )
                application.screenRemoved.disconnect(
                    refresh_projector_selector
                )

    def _save_diagnostics_preference_changed(self, checked: bool) -> None:
        self._settings.setValue(_SAVE_DIAGNOSTICS_SETTING, checked)
        self._settings.sync()

    def _live_preview_preference_changed(self, checked: bool) -> None:
        self._settings.setValue(_LIVE_PREVIEW_SETTING, checked)
        self._settings.sync()
        if not checked and self._snapshot_visible:
            CameraWindow._resume_live_camera(self)
            return
        if not CameraWindow._live_preview_wanted(self):
            CameraWindow._show_live_preview_off(self)
        CameraWindow._refresh_top_pane(self)

    def _refresh_top_pane(self) -> None:
        self._top_stack.setCurrentWidget(
            self._camera_panel
            if self._snapshot_visible or CameraWindow._live_preview_wanted(self)
            else self._physical_panel
        )

    def _live_preview_wanted(self) -> bool:
        return (
            self._live_preview_action.isChecked()
            or self._focus_dialog is not None
            or self._focus_pattern_preview_active
        )

    def _end_focus_pattern_preview(self) -> None:
        self._focus_pattern_preview_active = False

    def _camera_guide_grid(self) -> FloatArray | None:
        if self._focus_guide_grid is not None:
            return self._focus_guide_grid
        result = self._calibration_result
        if self._focus_pattern_preview_active and result is not None:
            return result.mapping.camera_grid
        return None

    def _show_live_preview_off(self) -> None:
        self._current_pixmap = None
        self._preview.clear()
        self._preview.setText(_LIVE_PREVIEW_OFF_TEXT)
        self._detection_status.setText(
            "Live preview off. Take a snapshot to detect the board."
        )

    def _set_board_illumination_percent(self, percent: int) -> None:
        if not 0 <= percent <= 100:
            raise ValueError(
                "Board illumination must be between 0% and 100%."
            )
        self._board_illumination_percent = percent
        self._projector_window.set_board_illumination_percent(percent)
        self._settings.setValue(_BOARD_ILLUMINATION_SETTING, percent)
        self._settings.sync()

    def _board_library_root(self) -> Path:
        return library_root(str(self._settings.value(ROOT_SETTING, "")))

    def _select_board_recognition_model(self, path: str, digest: str, *, selection: str = "") -> None:
        if (
            self._vision_tools.board_operation_in_progress()
            or self._pending_lichess_local_move is not None
            or self._reconciliation_requested
            or self._offline_restore_requested
        ):
            raise ValueError(
                "Finish the pending game, calibration, or diagnostic work, "
                "then apply the model selection again."
            )
        model = load_playable_model(Path(path) if path else None, digest)
        previous_path = self._settings.value(_BOARD_MODEL_PATH_SETTING, "")
        previous_digest = self._settings.value(_BOARD_MODEL_DIGEST_SETTING, "")
        previous_selection = self._settings.value(_BOARD_MODEL_APPROVAL_SETTING, "")
        self._settings.setValue(_BOARD_MODEL_PATH_SETTING, path)
        self._settings.setValue(_BOARD_MODEL_DIGEST_SETTING, digest)
        self._settings.setValue(_BOARD_MODEL_APPROVAL_SETTING, selection)
        self._settings.sync()
        if self._settings.status() != QSettings.Status.NoError:
            self._settings.setValue(_BOARD_MODEL_PATH_SETTING, previous_path)
            self._settings.setValue(_BOARD_MODEL_DIGEST_SETTING, previous_digest)
            self._settings.setValue(_BOARD_MODEL_APPROVAL_SETTING, previous_selection)
            raise OSError("Could not save the Board Recognition model selection.")
        self._board_model_selection = selection
        self._install_board_recognition_model(model, path, digest)

    def _install_board_recognition_model(self, model: BoardRecognitionModel, path: str, digest: str) -> None:
        self._occupancy_detector.set_model(model)
        self._reference_move_tracker.set_board_recognition_model(model)
        self._reference_move_tracker.reset_activity()
        self._latest_stable_occupied_ui = None
        self._gameplay_confirmation_occupied_ui = None
        self._offline_resync_confirmation = None
        self._board_model_path = path
        self._board_model_digest = digest

    def _refresh_approved_board_model(self) -> None:
        selection = getattr(self, "_board_model_selection", "")
        if not selection:
            return
        try:
            approval = approved_model(self._board_library_root(), selection)
            path = str(approval.artifact)
            if (path, approval.digest) != (self._board_model_path, self._board_model_digest):
                model = load_playable_model(approval.artifact, approval.digest)
                self._install_board_recognition_model(model, path, approval.digest)
        except (OSError, ValueError) as error:
            _show_message(self, "Board Recognition model", f"{error}\n\nKeeping the currently loaded model.")

    def _obstruction_library_root(self) -> Path:
        return obstruction_library.library_root(str(self._settings.value(obstruction_library.ROOT_SETTING, "")))

    def _select_obstruction_model(self, path: str, digest: str, *, selection: str = "") -> None:
        if (
            self._vision_tools.board_operation_in_progress()
            or self._vision_tools.obstruction_comparison_active
            or self._pending_lichess_local_move is not None
            or self._reconciliation_requested
            or self._offline_restore_requested
        ):
            raise ValueError("Finish pending game, calibration, or diagnostic work, then apply again.")
        detector = (
            ObstructionDetector(load_evaluated_obstruction_model(Path(path), digest)) if path else None
        )
        previous_path = self._settings.value(_OBSTRUCTION_MODEL_PATH_SETTING, "")
        previous_digest = self._settings.value(_OBSTRUCTION_MODEL_DIGEST_SETTING, "")
        previous_selection = self._settings.value(_OBSTRUCTION_MODEL_APPROVAL_SETTING, "")
        self._settings.setValue(_OBSTRUCTION_MODEL_PATH_SETTING, path)
        self._settings.setValue(_OBSTRUCTION_MODEL_DIGEST_SETTING, digest)
        self._settings.setValue(_OBSTRUCTION_MODEL_APPROVAL_SETTING, selection)
        self._settings.sync()
        if self._settings.status() != QSettings.Status.NoError:
            self._settings.setValue(_OBSTRUCTION_MODEL_PATH_SETTING, previous_path)
            self._settings.setValue(_OBSTRUCTION_MODEL_DIGEST_SETTING, previous_digest)
            self._settings.setValue(_OBSTRUCTION_MODEL_APPROVAL_SETTING, previous_selection)
            raise OSError("Could not save the Obstruction recognition model selection.")
        self._obstruction_model_selection = selection
        CameraWindow._install_obstruction_model(self, detector, path, digest)

    def _install_obstruction_model(self, detector: ObstructionDetector | None, path: str, digest: str) -> None:
        self._obstruction_model_path = path
        self._obstruction_model_digest = digest
        self._obstruction_ai = detector
        self._obstruction_ai_gate.reset()
        self._obstruction_ai_observed_at = None
        self._obstruction_baseline_deadline = None
        self._obstruction_frame = self._latest_frame
        self._obstruction_blocking = True
        self._obstruction_detected = False
        self._obstruction_crossing_started = None
        self._obstruction_crossing_reported = False
        self._vision_tools.gameplay_obstruction.reset()
        self._occupancy_detector.reset_observations()
        self._reference_move_tracker.reset_activity()
        self._gameplay_confirmation_occupied_ui = None
        self._latest_stable_occupied_ui = None
        self._offline_resync_confirmation = None
        self._update_obstruction_indicator()

    def _refresh_approved_obstruction_model(self) -> None:
        selection = getattr(self, "_obstruction_model_selection", "")
        if not selection:
            return
        try:
            approval = obstruction_library.approved_model(self._obstruction_library_root(), selection)
            path = str(approval.artifact)
            if (path, approval.digest) != (self._obstruction_model_path, self._obstruction_model_digest):
                detector = ObstructionDetector(load_evaluated_obstruction_model(approval.artifact, approval.digest))
                CameraWindow._install_obstruction_model(self, detector, path, approval.digest)
        except (OSError, ValueError) as error:
            CameraWindow._install_obstruction_model(self, None, "", "")
            _show_message(self, "Obstruction recognition model", f"{error}\n\nPhysical recognition is paused.")

    def _set_promotion_mode(self, mode: str) -> None:
        if mode not in ("auto-queen", "select-promoted-piece"):
            raise ValueError(f"Unsupported promotion mode: {mode}")
        self._promotion_mode = mode
        self._settings.setValue(_PROMOTION_MODE_SETTING, mode)
        self._settings.sync()

    def _set_project_turn_indicator(self, enabled: bool) -> None:
        self._project_turn_indicator = enabled
        self._settings.setValue(_PROJECT_TURN_INDICATOR_SETTING, enabled)
        self._settings.sync()
        if hasattr(self, "_projector_window"):
            self._update_projected_turn_indicator()

    @staticmethod
    def _default_projector_index(
        screens: Sequence[QScreen],
        saved_screen_name: str,
    ) -> int:
        for index, screen in enumerate(screens):
            if screen.name() == saved_screen_name:
                return index
        return -1

    @staticmethod
    def _projector_screen_label(
        screen: QScreen,
        primary_screen: QScreen | None,
    ) -> str:
        geometry = screen.geometry()
        primary_suffix = " (primary)" if screen is primary_screen else ""
        hardware_parts = [
            value
            for value in (screen.manufacturer(), screen.model())
            if value
        ]
        hardware = (
            f" [{' '.join(hardware_parts)}]" if hardware_parts else ""
        )
        return (
            f"{screen.name()}{hardware} - "
            f"{geometry.width()}x{geometry.height()} at "
            f"({geometry.x()}, {geometry.y()}){primary_suffix}"
        )

    def _available_screens_changed(self, _screen: QScreen) -> None:
        self._refresh_projector_screens(
            list(QGuiApplication.screens())
        )

    def _refresh_projector_screens(
        self,
        screens: Sequence[QScreen],
    ) -> None:
        primary_screen = QGuiApplication.primaryScreen()
        saved_screen_name = str(
            self._settings.value(_PROJECTOR_SETTING, "")
        )
        selected_index = CameraWindow._default_projector_index(
            screens,
            saved_screen_name,
        )
        self._projector_selector.blockSignals(True)
        self._projector_selector.clear()
        for screen in screens:
            self._projector_selector.addItem(
                CameraWindow._projector_screen_label(
                    screen,
                    primary_screen,
                )
            )
        self._screens = list(screens)
        self._projector_selector.setCurrentIndex(selected_index)
        self._projector_selector.setEnabled(bool(screens))
        self._projector_selector.blockSignals(False)
        if not 0 <= selected_index < len(self._screens):
            CameraWindow._handle_projector_lost(self)
            return
        if self._projector_lost:
            self._projector_lost = False
            self._open_projector()
            CameraWindow._restore_saved_calibration(self)
        elif self._calibration_result is None:
            CameraWindow._restore_saved_calibration(self)

    def _handle_projector_lost(self) -> None:
        CameraWindow._close_focus_dialog(self)
        if self._calibrator.active:
            self._calibrator.cancel()
        self._invalidate_calibration()
        if not self._projector_window.isVisible():
            self._projector_status.setText(
                "No projector display is available; the saved calibration "
                "waits for the projector."
            )
            return
        self._projector_lost = True
        self._projector_window.show_black()
        self._projector_window.close()
        self._suspend_selected_square()
        self._alignment_monitor.set_black()
        self._projector_status.setText(
            "Projector display disconnected; projector output stopped."
        )
        self._record_runtime_diagnostic(
            "projector-display-lost",
            self._projector_status.text(),
        )

    @staticmethod
    def _device_key(device: QCameraDevice) -> str:
        return bytes(device.id().toHex().data()).decode("ascii")

    @staticmethod
    def _external_camera_devices() -> list[QCameraDevice]:
        return [
            device
            for device in QMediaDevices.videoInputs()
            if _is_external_camera(
                device.description(),
                device.position(),
            )
        ]

    @staticmethod
    def _preferred_format(device: QCameraDevice) -> QCameraFormat | None:
        formats = list(device.videoFormats())
        if not formats:
            return None

        target_area = 1920 * 1080
        return min(
            formats,
            key=lambda camera_format: (
                abs(
                    camera_format.resolution().width()
                    * camera_format.resolution().height()
                    - target_area
                ),
                -camera_format.maxFrameRate(),
            ),
        )

    def _start_camera(self, device_index: int) -> None:
        if not 0 <= device_index < len(self._devices):
            raise RuntimeError(f"Camera index {device_index} is not available.")

        if self._camera is not None:
            self._camera.stop()

        device = self._devices[device_index]
        camera = QCamera(device, self)
        preferred_format = self._preferred_format(device)
        if preferred_format is not None:
            camera.setCameraFormat(preferred_format)
        camera.errorOccurred.connect(self._camera_error)
        self._capture_session.setCamera(camera)
        camera.start()
        self._camera = camera
        self._active_device_index = device_index

        self._latest_frame = None
        self._snapshot_visible = False
        self._clearance_view_visible = False
        self._snapshot_button.setEnabled(True)
        self._resume_button.setEnabled(False)
        self._settings.setValue(_CAMERA_SETTING, self._device_key(device))
        self._settings.setValue(
            _CAMERA_NAME_SETTING,
            device.description(),
        )
        self._settings.sync()

        active_format = camera.cameraFormat()
        resolution = active_format.resolution()
        self._camera_status.setText(
            f"{device.description()}: {resolution.width()}x{resolution.height()} "
            f"up to {active_format.maxFrameRate():.1f} FPS"
        )
        CameraWindow._acquire_camera_awake(self)
        self._detection_status.setText(
            "Starting live preview. Take a snapshot to detect the board."
        )
        CameraWindow._restore_saved_calibration(self)
        self._restore_move_reference()
        self._record_runtime_diagnostic(
            "camera-started",
            f"Camera started: {device.description()}.",
            details={
                "selected_index": device_index,
                "resolution": [resolution.width(), resolution.height()],
                "maximum_fps": active_format.maxFrameRate(),
            },
        )

    def _camera_selection_changed(self, selected_index: int) -> None:
        previous_index = self._active_device_index
        try:
            self._start_camera(selected_index)
        except RuntimeError as error:
            self._camera_selector.blockSignals(True)
            self._camera_selector.setCurrentIndex(previous_index)
            self._camera_selector.blockSignals(False)
            self._record_runtime_diagnostic(
                "camera-selection-failed",
                str(error),
                details={"requested_index": selected_index},
            )
            _show_message(self, "Camera error", str(error))

    def _camera_devices_changed(self) -> None:
        active_key = (
            self._device_key(self._devices[self._active_device_index])
            if 0 <= self._active_device_index < len(self._devices)
            else ""
        )
        devices = self._external_camera_devices()
        device_keys = [self._device_key(device) for device in devices]
        self._devices = devices

        self._camera_selector.blockSignals(True)
        self._camera_selector.clear()
        self._camera_selector.addItems(
            [device.description() for device in devices]
        )
        self._camera_selector.setEnabled(
            bool(devices) and not self._calibrator.active
        )

        if active_key in device_keys:
            self._active_device_index = device_keys.index(active_key)
            self._camera_selector.setCurrentIndex(self._active_device_index)
            self._camera_selector.blockSignals(False)
            return

        if self._camera is not None:
            self._camera.stop()
            self._camera = None
        CameraWindow._release_camera_awake(self)
        self._active_device_index = -1
        self._latest_frame = None
        self._current_pixmap = None
        self._preview.clear()
        CameraWindow._stop_projector_output_for_camera(self)
        self._invalidate_calibration()
        self._projector_status.setText(
            "Camera disconnected; projector output stopped."
        )

        if not devices:
            self._camera_selector.blockSignals(False)
            self._wait_for_external_camera()
            return

        saved_key = str(self._settings.value(_CAMERA_SETTING, ""))
        try:
            selected_index = _resolve_camera_index(
                [device.description() for device in devices],
                device_keys,
                saved_key,
                self._requested_camera_selector,
            )
        except RuntimeError as error:
            self._camera_selector.blockSignals(False)
            self._wait_for_external_camera(str(error))
            return

        if selected_index is None:
            self._camera_selector.setCurrentIndex(-1)
            self._camera_selector.blockSignals(False)
            self._wait_for_external_camera(
                "The previously selected camera is unavailable."
            )
            return
        self._camera_selector.setCurrentIndex(selected_index)
        self._camera_selector.blockSignals(False)
        self._start_camera(selected_index)

    def _acquire_camera_awake(self) -> None:
        try:
            self._camera_awake_inhibitor.acquire()
        except OSError as error:
            self._camera_status.setText(
                f"{self._camera_status.text()} Power-management warning: "
                "Windows may turn off the display or sleep automatically. "
                f"{error}"
            )
            self._record_runtime_diagnostic(
                "camera-awake-request-failed",
                str(error),
            )

    def _release_camera_awake(self) -> None:
        try:
            self._camera_awake_inhibitor.release()
        except OSError as error:
            self._camera_status.setText(
                "Power-management warning: the camera awake request could "
                f"not be released. {error}"
            )
            self._record_runtime_diagnostic(
                "camera-awake-release-failed",
                str(error),
            )

    def _wait_for_external_camera(self, detail: str | None = None) -> None:
        self._snapshot_button.setEnabled(False)
        self._resume_button.setEnabled(False)
        message = "Waiting for an external USB camera."
        if detail is not None:
            message = f"{message} {detail}"
        self._camera_status.setText(message)
        self._detection_status.setText(
            "The integrated webcam is not used."
        )

    def _camera_error(
        self,
        error: QCamera.Error,
        error_string: str,
    ) -> None:
        self._detection_status.setText(
            f"Camera error ({error.name}): {error_string}"
        )
        CameraWindow._stop_projector_output_for_camera(self)
        self._projector_status.setText(
            "Camera error; projector output stopped."
        )
        self._record_runtime_diagnostic(
            "camera-error",
            error_string,
            details={"error": error.name},
            include_images=True,
        )

    def _stop_projector_output_for_camera(self) -> None:
        CameraWindow._close_focus_dialog(self)
        if self._calibrator.active:
            self._calibrator.cancel()
        CameraWindow._stop_continuous_calibration(self)
        self._projector_window.show_black()
        self._suspend_selected_square()
        self._alignment_monitor.set_black()

    def _open_startup_projector(self) -> None:
        selected_index = self._projector_selector.currentIndex()
        if not 0 <= selected_index < len(self._screens):
            self._projector_lost = bool(self._settings.value(_PROJECTOR_SETTING, ""))
            self._projector_status.setText(
                "Waiting for the saved projector display."
                if self._projector_lost
                else "No projector display is selected. Choose one in Settings."
            )
            return
        self._black_projector()

    def _open_projector(self) -> bool:
        selected_index = self._projector_selector.currentIndex()
        if not 0 <= selected_index < len(self._screens):
            self._record_runtime_diagnostic(
                "projector-open-failed",
                "The selected projector display is no longer available.",
                details={"selected_index": selected_index},
            )
            _show_message(
                self,
                "Projector error",
                "The selected projector display is no longer available.",
            )
            return False

        screen = self._screens[selected_index]
        self._projector_window.show_black()
        try:
            self._projector_window.show_on_screen(screen)
        except RuntimeError as error:
            self._record_runtime_diagnostic(
                "projector-open-failed",
                str(error),
                details={"screen": screen.name()},
            )
            _show_message(self, "Projector error", str(error))
            return False

        self._alignment_monitor.set_black()
        self._settings.setValue(_PROJECTOR_SETTING, screen.name())
        self._settings.setValue(
            _PROJECTOR_LABEL_SETTING,
            CameraWindow._projector_screen_label(
                screen,
                QGuiApplication.primaryScreen(),
            ),
        )
        self._settings.sync()
        geometry = screen.geometry()
        self._projector_status.setText(
            f"Projector open black on {screen.name()} at "
            f"{geometry.width()}x{geometry.height()}."
        )
        self._record_runtime_diagnostic(
            "projector-opened",
            self._projector_status.text(),
            details={"screen": screen.name()},
        )
        return True

    def _start_projector_calibration(self) -> None:
        if self._latest_frame is None:
            _show_message(
                self,
                "Projector calibration",
                "No camera frame is available yet.",
            )
            return
        if not self._open_projector():
            return

        selected_index = self._projector_selector.currentIndex()
        screen_geometry = self._screens[selected_index].geometry()
        previous_calibration_available = self._calibration_result is not None
        self._record_runtime_diagnostic(
            "calibration-start-requested",
            "Full projector calibration requested.",
            details={
                "operation": "full",
                "previous_calibration_available": (
                    previous_calibration_available
                ),
            },
            include_images=True,
        )
        self._suspend_selected_square()
        try:
            self._calibrator.start(
                screen_geometry.width(),
                screen_geometry.height(),
            )
        except (RuntimeError, ValueError) as error:
            self._projector_window.show_black()
            _show_message(self, "Projector calibration", str(error))

    def _start_coded_projector_calibration(self) -> None:
        if self._latest_frame is None:
            _show_message(
                self,
                "Coded-pattern calibration",
                "No camera frame is available yet.",
            )
            return
        if not self._open_projector():
            return

        self._suspend_selected_square()
        selected_index = self._projector_selector.currentIndex()
        screen_geometry = self._screens[selected_index].geometry()
        self._record_runtime_diagnostic(
            "calibration-start-requested",
            "Coded-pattern calibration requested.",
            details={
                "operation": "coded-pattern",
                "previous_calibration_available": (
                    self._calibration_result is not None
                ),
            },
            include_images=True,
        )
        try:
            self._calibrator.start_coded_pattern(
                screen_geometry.width(),
                screen_geometry.height(),
            )
        except (RuntimeError, ValueError) as error:
            self._projector_window.show_black()
            _show_message(
                self,
                "Coded-pattern calibration",
                str(error),
            )

    def _start_adaptive_projector_calibration(
        self,
        completion_stage: Literal[
            "pattern-only", "gray-code", "full"
        ] = "full",
    ) -> bool:
        title = {
            "pattern-only": "Simple calibration",
            "gray-code": "Calibration without dots",
            "full": "Full calibration",
        }[completion_stage]
        if self._latest_frame is None:
            _show_message(
                self,
                title,
                "No camera frame is available yet.",
            )
            return False
        if not self._open_projector():
            return False

        CameraWindow._close_focus_dialog(self)
        if self._clearance_view_visible:
            self._resume_live_camera()
        self._suspend_selected_square()
        selected_index = self._projector_selector.currentIndex()
        screen_geometry = self._screens[selected_index].geometry()
        active_mapping = (
            self._calibration_result.mapping
            if self._calibration_result is not None
            else getattr(self, "_calibration_fallback_mapping", None)
        )
        self._record_runtime_diagnostic(
            "calibration-start-requested",
            f"{title} requested.",
            details={
                "operation": completion_stage,
                "previous_calibration_available": (
                    active_mapping is not None
                ),
            },
            include_images=True,
        )
        try:
            self._calibrator.start_adaptive_cropped(
                screen_geometry.width(),
                screen_geometry.height(),
                completion_stage=completion_stage,
                verified_camera_grid=(
                    self._calibration_result.mapping.camera_grid
                    if self._calibration_result is not None
                    and self._camera_geometry_ready
                    else None
                ),
                active_mapping=(
                    active_mapping
                ),
            )
        except (RuntimeError, ValueError) as error:
            self._projector_window.show_black()
            _show_message(self, title, str(error))
            return False
        return True

    def _start_quick_verification(self) -> None:
        result = self._calibration_result
        if result is None:
            _show_message(
                self,
                "Quick calibration verification",
                "No matching saved calibration is available.",
            )
            return
        if self._latest_frame is None:
            _show_message(
                self,
                "Quick calibration verification",
                "No camera frame is available yet.",
            )
            return
        if not self._open_projector():
            return

        self._suspend_selected_square()
        selected_index = self._projector_selector.currentIndex()
        screen_geometry = self._screens[selected_index].geometry()
        self._record_runtime_diagnostic(
            "calibration-start-requested",
            "Quick calibration verification requested.",
            details={"operation": "quick-verification"},
            include_images=True,
        )
        try:
            self._calibrator.start_verification(
                result,
                screen_geometry.width(),
                screen_geometry.height(),
            )
        except (RuntimeError, ValueError) as error:
            self._projector_window.show_black()
            _show_message(
                self,
                "Quick calibration verification",
                str(error),
            )

    def _start_validation_only(self) -> None:
        result = self._calibration_result
        if result is None:
            _show_message(
                self,
                "Projector calibration validation",
                "No matching saved calibration is available.",
            )
            return
        if self._latest_frame is None:
            _show_message(
                self,
                "Projector calibration validation",
                "No camera frame is available yet.",
            )
            return
        if not self._open_projector():
            return

        self._suspend_selected_square()
        selected_index = self._projector_selector.currentIndex()
        screen_geometry = self._screens[selected_index].geometry()
        self._record_runtime_diagnostic(
            "calibration-start-requested",
            "Calibration validation requested.",
            details={"operation": "validation"},
            include_images=True,
        )
        try:
            self._calibrator.start_validation_only(
                result,
                screen_geometry.width(),
                screen_geometry.height(),
            )
        except (RuntimeError, ValueError) as error:
            self._projector_window.show_black()
            _show_message(
                self,
                "Projector calibration validation",
                str(error),
            )

    def _cancel_local_move_projection(self) -> None:
        self._offline_move_marking_active = False
        self._offline_move_marking_blackout_pending = False
        self._offline_move_marking_generation += 1
        self._illegal_correction_projection_active = False
        self._illegal_correction_blackout_pending = False
        self._illegal_correction_generation += 1
        self._illegal_correction_physical_squares = ()
        self._illegal_correction_last_projected_move = None
        self._resume_board_edge_activity_indicator()

    def _black_projector(self) -> None:
        lichess_guidance_active = self._lichess_guidance_projection_active
        CameraWindow._cancel_local_move_projection(self)
        if self._calibrator.active:
            self._calibrator.cancel()
        if not self._continuous_calibration.active:
            self._restore_saved_calibration()
            return
        if not self._open_projector():
            return
        self._suspend_selected_square()
        if lichess_guidance_active:
            self._begin_lichess_guidance_observation()
            return
        self._projector_status.setText(
            "Projector is black; the selected board square is remembered."
        )

    def _show_focus_pattern(self) -> None:
        if not self._open_projector():
            return
        CameraWindow._stop_continuous_calibration(self)
        selected_index = self._projector_selector.currentIndex()
        geometry = self._screens[selected_index].geometry()
        self._projector_window.show_pattern(
            focus_pattern(geometry.width(), geometry.height())
        )
        self._focus_pattern_preview_active = True
        self._suspend_selected_square()
        self._alignment_monitor.set_paused("focus pattern")
        self._projector_status.setText(
            "Showing the projector focus pattern. Select Black when finished."
        )

    def _close_projector(self) -> None:
        self._projector_lost = False
        if self._calibrator.active:
            self._calibrator.cancel()
        CameraWindow._stop_continuous_calibration(self)
        self._projector_window.show_black()
        self._projector_window.close()
        self._suspend_selected_square()
        self._alignment_monitor.set_black()
        self._projector_status.setText("Projector closed.")

    def _show_calibrated_grid(self) -> None:
        if not self._open_projector():
            return
        self._projector_window.set_calibration_overlays_suppressed(False)
        try:
            self._projector_window.show_grid()
        except RuntimeError as error:
            _show_message(self, "Projector calibration", str(error))
            return
        self._suspend_selected_square()
        self._alignment_monitor.set_paused("full-board grid preview")
        self._projector_status.setText(
            "Projecting the calibrated 8x8 board grid."
        )

    def _show_calibrated_squares(self) -> None:
        if not self._open_projector():
            return
        try:
            self._projector_window.show_all_squares()
        except RuntimeError as error:
            _show_message(self, "Projector calibration", str(error))
            return
        self._suspend_selected_square()
        self._alignment_monitor.set_paused("all-squares preview")
        self._projector_status.setText(
            "Projecting inset red fills over all 64 squares."
        )

    def _projector_calibration_status(self, message: str) -> None:
        self._projector_status.setText(message)

    def _projector_calibration_progress(
        self,
        value: int,
        maximum: int,
    ) -> None:
        self._calibration_progress.setRange(0, maximum)
        self._calibration_progress.setValue(value)

    def _projector_calibration_active(self, active: bool) -> None:
        self._projector_window.set_calibration_overlays_suppressed(active)
        self._calibration_progress.setVisible(active)
        self._camera_selector.setEnabled(not active)
        self._projector_selector.setEnabled(not active)
        self._open_projector_button.setEnabled(not active)
        self._focus_pattern_button.setEnabled(not active)
        self._close_projector_button.setEnabled(not active)
        self._snapshot_button.setEnabled(not active and not self._snapshot_visible)
        CameraWindow._refresh_board_interaction(self)
        if active:
            self._alignment_monitor.set_paused("projector calibration")

    def _cancel_projector_calibration(self) -> None:
        self._calibrator.cancel()
        self._projector_window.set_calibration_overlays_suppressed(False)
        self._restore_remembered_square()
        self._record_runtime_diagnostic(
            "calibration-cancelled",
            "Projector calibration was cancelled.",
        )

    def _projector_calibration_completed(
        self,
        result: CalibrationResult,
    ) -> None:
        if self._latest_frame is not None:
            frame_shape = self._latest_frame.shape[:2]
            framing_error, visible_squares = _camera_framing_report(
                frame_shape,
                result.mapping.camera_grid,
            )
            if framing_error is not None:
                self._projector_window.show_black()
                self._projector_window.set_calibration_overlays_suppressed(
                    False
                )
                self._alignment_monitor.set_black()
                self._restore_remembered_square()
                self._calibration_progress.setVisible(True)
                self._projector_status.setText(
                    f"Calibration rejected: {framing_error}"
                )
                self._record_runtime_diagnostic(
                    "calibration-framing-rejected",
                    framing_error,
                    details={"visible_band_squares": visible_squares},
                )
                _show_message(self, "Calibration rejected", framing_error)
                return
        self._activate_calibration_result(result)
        self._projector_window.show_black()
        self._projector_window.set_calibration_overlays_suppressed(False)
        self._alignment_monitor.set_black()
        self._restore_remembered_square()
        self._calibration_progress.setVisible(True)
        if self._snapshot_visible:
            CameraWindow._resume_live_camera(self)
        if self._latest_frame is None:
            return
        selected_screen = self._screens[
            self._projector_selector.currentIndex()
        ]
        active_device = self._devices[self._active_device_index]
        camera_height, camera_width = self._latest_frame.shape[:2]
        projector_geometry = selected_screen.geometry()
        try:
            saved_path = self._calibration_store.save(
                result,
                camera_name=active_device.description(),
                camera_id=self._device_key(active_device),
                camera_resolution=(camera_width, camera_height),
                projector_name=selected_screen.name(),
                projector_resolution=(
                    projector_geometry.width(),
                    projector_geometry.height(),
                ),
            )
        except OSError as error:
            _show_message(
                self,
                "Calibration save failed",
                str(error),
            )
            self._projector_status.setText(
                f"{self._projector_status.text()} Saving failed."
            )
        else:
            self._projector_status.setText(
                f"{self._projector_status.text()} "
                f"Saved to calibrations/{saved_path.name}."
            )
        CameraWindow._warn_camera_framing(
            self,
            (camera_height, camera_width),
            result.mapping.camera_grid,
        )
        self._record_runtime_diagnostic(
            "calibration-completed",
            self._projector_status.text(),
            details={
                **self._calibrator.diagnostic_details,
                "board_confidence": result.board_detection.confidence,
                "board_method": result.board_detection.method,
                "board_reprojection_error_pixels": (
                    result.board_detection.reprojection_error
                ),
                "mapping_coverage_ratio": result.mapping.coverage_ratio,
                "mapping_inlier_ratio": result.mapping.inlier_ratio,
                "mapping_rms_error_projector_pixels": (
                    result.mapping.rms_error
                ),
                "calibration_mode": result.mode,
                "validation_rms_error_camera_pixels": (
                    None
                    if result.validation is None
                    else result.validation.rms_error
                ),
                "validation_maximum_error_camera_pixels": (
                    None
                    if result.validation is None
                    else result.validation.maximum_error
                ),
            },
            include_images=True,
            additional_images={
                f"calibration-{name}": image
                for name, image in (
                    self._calibrator.diagnostic_captures.items()
                )
                if name == "plane-support"
            },
        )

    def _projector_calibration_failed(self, message: str) -> None:
        self._projector_window.set_calibration_overlays_suppressed(False)
        self._projector_window.show_black()
        if self._calibrator.quick_verification:
            operation = "Quick realignment"
        elif self._calibrator.validation_only:
            operation = "Validation"
        elif self._calibrator.coded_pattern_mode:
            operation = "Populated calibration"
        elif self._calibrator.adaptive_cropped_mode:
            operation = {
                "pattern-only": "Simple calibration",
                "gray-code": "Calibration without dots",
                "full": "Full calibration",
            }[self._calibrator.adaptive_completion_stage]
        else:
            operation = "Empty-board calibration"
        if (
            self._calibration_result is not None
            and (
                self._calibrator.coded_pattern_mode
                or self._calibrator.adaptive_cropped_mode
            )
        ):
            self._alignment_monitor.set_black()
            CameraWindow._refresh_calibration_indicators(self)
            status = (
                f"{operation} failed: {message} The previous active "
                "mapping remains active."
            )
            if self._calibrator.adaptive_cropped_mode:
                map_shown = CameraWindow._show_calibration_support_map(self)
                action = CameraWindow._calibration_failure_action(
                    self,
                    map_shown,
                )
                status = f"{status} {action}"
            self._projector_status.setText(status)
            self._record_runtime_diagnostic(
                "calibration-failed",
                message,
                details={
                    "operation": operation,
                    "previous_calibration_retained": True,
                    "previous_calibration_invalidated": False,
                    **self._calibrator.diagnostic_details,
                },
                include_images=True,
                additional_images={
                    f"calibration-{name}": image
                    for name, image in (
                        self._calibrator.diagnostic_captures.items()
                    )
                },
            )
            if self._calibrator.adaptive_cropped_mode:
                CameraWindow._show_calibration_failure_dialog(
                    self,
                    "Projector calibration failed",
                    f"{message} The previous mapping remains active.",
                    action,
                )
            return
        if self._calibration_result is not None:
            invalidation_error = self._invalidate_saved_calibration()
            self._invalidate_calibration()
            self._set_calibration_indicator(
                self._projector_calibration_indicator,
                "Projector calibration",
                "error",
                message,
            )
            self._projector_status.setText(
                f"{operation} failed: {message} The previous mapping was "
                "invalidated; recalibration is required."
            )
            if invalidation_error is not None:
                self._projector_status.setText(
                    f"{self._projector_status.text()} {invalidation_error}"
                )
            if self._calibrator.validation_only:
                _show_message(
                    self,
                    "Projector calibration validation failed",
                    message,
                )
            self._record_runtime_diagnostic(
                "calibration-failed",
                message,
                details={
                    "operation": operation,
                    "previous_calibration_retained": False,
                    "previous_calibration_invalidated": True,
                },
                include_images=True,
                additional_images={
                    f"calibration-{name}": image
                    for name, image in (
                        self._calibrator.diagnostic_captures.items()
                    )
                },
            )
            return
        self._invalidate_calibration()
        self._set_calibration_indicator(
            self._projector_calibration_indicator,
            "Projector calibration",
            "error",
            message,
        )
        self._record_runtime_diagnostic(
            "calibration-failed",
            message,
            details={
                "operation": operation,
                "previous_calibration_retained": False,
                **self._calibrator.diagnostic_details,
            },
            include_images=True,
            additional_images={
                f"calibration-{name}": image
                for name, image in self._calibrator.diagnostic_captures.items()
            },
        )
        if self._calibrator.adaptive_cropped_mode:
            map_shown = CameraWindow._show_calibration_support_map(self)
            action = CameraWindow._calibration_failure_action(self, map_shown)
            self._projector_status.setText(
                f"{operation} failed: {message} {action}"
            )
            CameraWindow._show_calibration_failure_dialog(
                self,
                "Projector calibration failed",
                message,
                action,
            )
            return
        _show_message(
            self,
            "Projector calibration failed",
            message,
        )

    def _copy_physical_board_fen(self) -> None:
        fen = position_fen_with_inferred_rights(self._board_widget.pieces)
        QGuiApplication.clipboard().setText(fen)
        self.statusBar().showMessage("Physical position FEN copied.", 3000)

    def _copy_physical_board_image(self) -> None:
        QGuiApplication.clipboard().setPixmap(
            self._board_widget.rendered_board_pixmap()
        )
        self.statusBar().showMessage("Physical board image copied.", 3000)

    def _copy_lichess_board_fen(self) -> None:
        fen = (
            self._lichess_game_controller.server_fen
            if self._lichess_game_controller is not None
            else position_fen_with_inferred_rights(
                self._lichess_board_widget.pieces
            )
        )
        QGuiApplication.clipboard().setText(fen)
        self.statusBar().showMessage("Lichess position FEN copied.", 3000)

    def _copy_lichess_board_image(self) -> None:
        QGuiApplication.clipboard().setPixmap(
            self._lichess_board_widget.rendered_board_pixmap()
        )
        self.statusBar().showMessage("Lichess board image copied.", 3000)

    def _show_current_lichess_game(self) -> None:
        game = self._displayed_lichess_game()
        if game is None:
            return
        message_box = QMessageBox(self)
        message_box.setIcon(QMessageBox.Icon.NoIcon)
        message_box.setWindowTitle("Current Lichess game")
        message_box.setText(
            _current_lichess_game_text(
                game,
                clocks_available=self._lichess_clocks_available,
                synchronization_status=self._lichess_sync_status.text(),
            )
        )
        message_box.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        message_box.exec()

    def _board_square_clicked(self, row: int, column: int) -> None:
        promotion = getattr(self, "_pending_promotion_selection", None)
        if promotion is not None:
            if (row, column) == promotion.move[1] and promotion.piece is not None:
                CameraWindow._confirm_promotion_on_board(self, promotion)
            else:
                self._piece_status.setText(
                    "Finish the pending promotion first. After selecting a piece, "
                    "click the promotion destination to confirm it manually."
                )
            return
        if self._game_mode == "offline-game" and self._lichess_game_controller is None:
            CameraWindow._select_offline_board_square(self, (row, column))
            return
        self._project_board_square(row, column)

    def _confirm_promotion_on_board(self, selection: _PendingPromotionSelection) -> None:
        if selection.stage == "manual-blackout":
            self._piece_status.setText("Waiting for a fresh, clear view to complete the confirmed promotion.")
            return
        piece = selection.piece
        if piece is None:
            return
        controller = self._lichess_game_controller
        fen = self._legal_game.fen if controller is None else controller.server_fen
        piece_name = {"q": "queen", "r": "rook", "b": "bishop", "n": "knight"}[piece]
        source, destination = map(square_name, selection.move)
        answer = QMessageBox.question(
            self, "Confirm promotion",
            f"Confirm {source} to {destination}, promoting to {piece_name}?\n\n"
            f"Verify that {source} and the projected choice squares are empty, "
            f"and that {destination} holds the piece or a same-colour substitute.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if self._pending_promotion_selection is not selection or selection.piece != piece:
            self._piece_status.setText("The pending promotion changed; no manual move was applied.")
            return
        selection.generation += 1
        generation = selection.generation
        selection.stage = "manual-blackout"
        selection.manual_controller = controller
        selection.manual_fen = fen
        selection.blackout_frame = self._latest_frame
        selection.blackout_ready = False
        self._projector_window.show_black()
        self._alignment_monitor.set_black()
        self._piece_status.setText("Waiting for a fresh, clear view to complete the confirmed promotion.")

        def finish() -> None:
            if self._pending_promotion_selection is selection:
                self._finish_promotion_blackout(generation)

        QTimer.singleShot(1000, finish)

    def _project_board_square(self, row: int, column: int) -> None:
        clicked_square = f"{chr(ord('a') + column)}{8 - row}"
        if self._calibration_result is None:
            self._projector_status.setText(
                "No matching projector calibration is available."
            )
            self._record_runtime_diagnostic(
                "board-square-projection-rejected",
                self._projector_status.text(),
                details={
                    "square": clicked_square,
                    "calibration_available": (
                        self._calibration_result is not None
                    ),
                },
                include_images=True,
            )
            return
        if self._piece_side_orientation_needs_detection:
            self._projector_status.setText(
                "Square projection unavailable until White-side orientation "
                "is resolved."
            )
            self._record_runtime_diagnostic(
                "board-square-projection-rejected",
                self._projector_status.text(),
                details={
                    "square": clicked_square,
                    "reason": "white-side-orientation-unresolved",
                },
                include_images=True,
            )
            return
        self._record_runtime_diagnostic(
            "board-square-clicked",
            f"Physical board square {clicked_square} was clicked.",
            details={"square": clicked_square},
        )
        self._remembered_board_square = (row, column)
        self._board_widget.set_selected_square((row, column))
        if self._selected_board_square == (row, column):
            self._black_projector()
            return
        if not self._open_projector():
            return
        self._pending_board_square = (row, column)
        self._projector_status.setText(
            "Capturing a black reference before projecting the selected square."
        )
        QTimer.singleShot(
            250,
            lambda: self._project_board_square_after_black(row, column),
        )

    def _project_board_square_after_black(
        self,
        row: int,
        column: int,
    ) -> None:
        clicked_square = f"{chr(ord('a') + column)}{8 - row}"
        if (
            self._pending_board_square != (row, column)
            or self._calibration_result is None
        ):
            return
        if self._latest_frame is not None:
            self._alignment_monitor.capture_black_reference(
                self._latest_frame
            )
            self._detect_current_board_orientation()
        try:
            physical_row, physical_column = self._physical_board_square(
                row,
                column,
            )
            self._projector_window.show_square(
                physical_row,
                physical_column,
                light_square=(row + column) % 2 == 0,
            )
        except (RuntimeError, ValueError) as error:
            self._pending_board_square = None
            self._record_runtime_diagnostic(
                "board-square-projection-failed",
                str(error),
                details={"square": clicked_square},
                include_images=True,
            )
            _show_message(self, "Square projection", str(error))
            return

        self._pending_board_square = None
        self._selected_board_square = (row, column)
        self._remembered_board_square = (row, column)
        self._board_widget.set_selected_square((row, column))
        square_name = f"{chr(ord('a') + column)}{8 - row}"
        verify_projection = (
            (row, column) not in self._piece_synchronizer.position
        )
        self._alignment_monitor.set_selected_square(
            physical_row,
            physical_column,
            verify_projection=verify_projection,
        )
        self._projector_status.setText(
            f"Projecting {square_name} (row {row + 1}, column {column + 1})."
        )
        self._record_runtime_diagnostic(
            "board-square-projected",
            self._projector_status.text(),
            details={
                "square": square_name,
                "physical_row": physical_row,
                "physical_column": physical_column,
                "optical_alignment_check": verify_projection,
            },
            include_images=True,
        )
        QTimer.singleShot(
            1000,
            lambda: self._finish_selected_square_projection(row, column),
        )

    def _finish_selected_square_projection(
        self,
        row: int,
        column: int,
    ) -> None:
        if (
            self._selected_board_square != (row, column)
            or self._projector_window.output_mode != "selected_square"
        ):
            return
        self._black_projector()
        self._projector_status.setText(
            "Square illumination finished; projector returned to black."
        )

    def _activate_calibration_result(
        self,
        result: CalibrationResult,
        *,
        live_verified: bool = True,
        projector_alignment_verified: bool = False,
        camera_changed: bool = False,
        recovery_occupied_squares: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        CameraWindow._cancel_pending_alignment_mapping(self)
        self._camera_geometry_ready = live_verified
        self._projector_validation_live = (
            live_verified and result.validation is not None
        )
        self._projector_alignment_verified = projector_alignment_verified
        self._calibration_result = result
        self._verified_calibration_result = result
        self._calibration_fallback_mapping = None
        self._board_orientation_needs_detection = True
        self._piece_side_orientation_needs_detection = True
        self._suspend_selected_square()
        self._projector_window.set_calibration_overlays_suppressed(
            not live_verified
        )
        self._reset_occupancy(
            "Occupancy stabilizing with the verified calibration."
            if live_verified
            else "Occupancy waiting for live camera-grid verification."
        )
        self._projector_window.set_projector_grid(
            result.mapping.projector_grid
        )
        self._board_widget.setEnabled(True)
        self._reconcile_button.setEnabled(
            _RECONCILIATION_ENABLED
            and self._piece_synchronizer.initialized
        )
        self._show_grid_button.setEnabled(True)
        self._show_squares_button.setEnabled(True)
        selected_screen = self._screens[
            self._projector_selector.currentIndex()
        ]
        geometry = selected_screen.geometry()
        self._alignment_monitor.configure(
            result,
            (geometry.width(), geometry.height()),
            startup_verification=not live_verified,
            camera_changed=camera_changed,
            recovery_occupied_squares=recovery_occupied_squares,
        )
        CameraWindow._refresh_calibration_indicators(self)

    def _invalidate_calibration(self) -> None:
        CameraWindow._stop_continuous_calibration(self)
        CameraWindow._cancel_pending_alignment_mapping(self)
        self._camera_geometry_ready = False
        self._projector_validation_live = False
        self._projector_alignment_verified = False
        self._calibration_result = None
        self._verified_calibration_result = None
        self._calibration_fallback_mapping = None
        self._suspend_selected_square()
        self._reset_occupancy(
            "Occupancy unavailable: projector/camera calibration is not verified."
        )
        self._projector_window.clear_projector_grid()
        CameraWindow._refresh_board_interaction(self)
        self._reconciliation_requested = False
        self._reconcile_button.setText("Reconcile physical board")
        self._reconcile_button.setEnabled(False)
        self._show_grid_button.setEnabled(False)
        self._show_squares_button.setEnabled(False)
        self._alignment_monitor.clear()
        self._set_calibration_indicator(
            self._camera_calibration_indicator,
            "Camera calibration",
            "unknown",
        )
        self._set_calibration_indicator(
            self._projector_calibration_indicator,
            "Projector calibration",
            "unknown",
        )

    @staticmethod
    def _set_calibration_indicator(
        label: QLabel,
        title: str,
        state: str,
        detail: str = "",
    ) -> None:
        appearances = {
            "ok": ("OK", "#2e7d32"),
            "unverified": ("UNVERIFIED", "#ef6c00"),
            "error": ("ERROR", "#c62828"),
            "unknown": ("NOT CALIBRATED", "#616161"),
        }
        text, background = appearances[state]
        label.setText(f"{title}: {text}")
        label.setStyleSheet(
            f"background: {background}; color: white; font-weight: bold; "
            "border-radius: 4px; padding: 5px 9px;"
        )
        label.setToolTip(detail)

    def _refresh_calibration_indicators(self) -> None:
        result = self._calibration_result
        if result is None:
            return
        live_verified = self._camera_geometry_ready
        validation = getattr(result, "validation", None)
        self._set_calibration_indicator(
            self._camera_calibration_indicator,
            "Camera calibration",
            "ok" if live_verified else "unverified",
            (
                "The current live camera grid was verified."
                if live_verified
                else "A calibration is loaded; live camera-grid verification "
                "is pending."
            ),
        )
        projector_verified = (
            validation is not None and self._projector_validation_live
        )
        alignment_verified = self._projector_alignment_verified
        if alignment_verified:
            projector_detail = (
                "The active mapping passed live optical alignment verification."
            )
        elif projector_verified:
            projector_detail = (
                "The active mapping passed independent projector validation."
            )
        elif validation is None:
            projector_detail = (
                "The active mapping has no independent projector validation."
            )
        else:
            projector_detail = (
                "Saved projector validation is not a live check. "
                "Waiting for automatic optical verification."
            )
        self._set_calibration_indicator(
            self._projector_calibration_indicator,
            "Projector calibration",
            "ok" if alignment_verified or projector_verified else "unverified",
            projector_detail,
        )

    def _alignment_monitor_status(self, message: str) -> None:
        self._alignment_status.setText(message)

    def _alignment_mapping_updated(
        self,
        mapping: MappingResult,
        displacement: float,
    ) -> None:
        if self._calibration_result is None:
            return
        if self._reference_move_tracker.initialized:
            self._pending_alignment_mapping = (mapping, displacement)
            self._pending_alignment_mapping_generation += 1
            self._pending_alignment_mapping_verified = False
            generation = self._pending_alignment_mapping_generation
            self._projector_status.setText(
                f"Board movement of {displacement:.1f} camera pixels detected; "
                "waiting for physical move evaluation before remapping."
            )
            QTimer.singleShot(
                _ALIGNMENT_REMAP_DELAY_MILLISECONDS,
                lambda: self._finish_pending_alignment_mapping(generation),
            )
            return
        self._apply_alignment_mapping_update(mapping, displacement)

    def _finish_pending_alignment_mapping(
        self,
        generation: int,
    ) -> None:
        if (
            generation != self._pending_alignment_mapping_generation
            or self._pending_alignment_mapping is None
            or self._calibration_result is None
        ):
            return
        if self._alignment_mapping_conflicts_with_move_evaluation():
            QTimer.singleShot(
                _ALIGNMENT_REMAP_RETRY_MILLISECONDS,
                lambda: self._finish_pending_alignment_mapping(generation),
            )
            return
        mapping, displacement = self._pending_alignment_mapping
        self._pending_alignment_mapping = None
        self._apply_alignment_mapping_update(mapping, displacement)
        if self._pending_alignment_mapping_verified:
            self._verified_calibration_result = self._calibration_result
            self._pending_alignment_mapping_verified = False

    def _alignment_mapping_conflicts_with_move_evaluation(self) -> bool:
        return (
            self._pending_lichess_local_move is not None
            or self._pending_promotion_selection is not None
            or self._last_rejected_move is not None
            or bool(getattr(self, "_illegal_board_change_squares", ()))
            or self._last_runtime_tracker_state
            in _ALIGNMENT_REMAP_PROTECTED_TRACKER_STATES
        )

    def _cancel_pending_alignment_mapping(self) -> None:
        self._pending_alignment_mapping = None
        self._pending_alignment_mapping_generation = (
            getattr(self, "_pending_alignment_mapping_generation", 0) + 1
        )
        self._pending_alignment_mapping_verified = False

    def _apply_alignment_mapping_update(
        self,
        mapping: MappingResult,
        displacement: float,
    ) -> None:
        if self._calibration_result is None:
            return
        self._calibration_result = replace(
            self._calibration_result,
            mapping=mapping,
        )
        self._reset_occupancy(
            "Occupancy stabilizing after board movement."
        )
        self._reference_move_tracker.note_camera_grid_remap()
        self._projector_window.set_projector_grid(mapping.projector_grid)
        if self._selected_board_square is not None:
            row, column = self._selected_board_square
            physical_row, physical_column = self._physical_board_square(
                row,
                column,
            )
            self._projector_window.show_square(
                physical_row,
                physical_column,
                light_square=(row + column) % 2 == 0,
            )
        self._projector_status.setText(
            f"Board moved {displacement:.1f} camera pixels; projected "
            "coordinates were updated without full recalibration."
        )
        self._refresh_pending_lichess_guidance()

    def _alignment_mapping_verified(self, _mapping: MappingResult) -> None:
        if self._calibration_result is None:
            return
        if self._pending_alignment_mapping is not None:
            self._pending_alignment_mapping_verified = True
            if self._alignment_mapping_conflicts_with_move_evaluation():
                return
            mapping, displacement = self._pending_alignment_mapping
            self._pending_alignment_mapping = None
            self._apply_alignment_mapping_update(mapping, displacement)
            self._pending_alignment_mapping_verified = False
        self._verified_calibration_result = self._calibration_result

    def _camera_grid_checked(self) -> None:
        if self._camera_geometry_ready:
            return
        self._camera_geometry_ready = True
        CameraWindow._refresh_calibration_indicators(self)
        if (
            self._latest_frame is not None
            and self._calibration_result is not None
        ):
            CameraWindow._warn_camera_framing(
                self,
                self._latest_frame.shape[:2],
                self._calibration_result.mapping.camera_grid,
            )
        self._projector_window.set_calibration_overlays_suppressed(False)
        self._projector_status.setText(
            "Live camera grid verified against the saved calibration."
        )
        self._reset_occupancy(
            "Occupancy stabilizing after camera-grid verification."
        )

    def _suspend_selected_square(self) -> None:
        self._selected_board_square = None
        self._pending_board_square = None
        self._board_widget.set_selected_square(None)

    def _reset_occupancy(self, status: str) -> None:
        CameraWindow._clear_offline_board_selection(self)
        self._offline_resync_confirmation = None
        vision_discontinuity(self, "Occupancy or camera geometry reset.")
        self._occupancy_detector.reset()
        self._reference_move_tracker.reset_activity()
        self._latest_stable_occupied_ui = None
        self._gameplay_occupancy_refresh_pending = False
        self._gameplay_confirmation_occupied_ui = None
        self._automatic_start_probe_ready_at = (
            monotonic() + _AUTOMATIC_START_PROBE_INTERVAL_SECONDS
        )
        self._board_widget.set_occupied_squares(())
        self._occupancy_status.setText(status)
        if getattr(self, "_illegal_board_change_needs_confirmation", False):
            self._piece_status.setText(_OFFLINE_CORRECTION_CONFIRMATION_MESSAGE)
        elif getattr(self, "_illegal_board_change_squares", ()):
            self._piece_status.setText("Illegal board change. Restore all squares marked in red.")
        elif self._last_rejected_move is not None:
            self._piece_status.setText(
                _illegal_correction_message(
                    self._last_rejected_move,
                    self._legal_game,
                )
            )
        elif self._piece_synchronizer.initialized:
            self._piece_status.setText(
                "Piece position retained while occupancy restabilizes."
            )
        else:
            self._piece_status.setText(
                "Piece position is not synchronized."
            )

    def _reset_board_edge_activity_indicator(self) -> None:
        self._board_edge_activity_detector.reset()
        self._board_edge_indicator_active = False
        self._board_edge_indicator_active_since = None
        self._board_edge_indicator_last_stuck_diagnostic_at = None

    def _suspend_board_edge_activity_indicator(self) -> None:
        self._board_edge_activity_suspended = True
        self._reset_board_edge_activity_indicator()

    def _resume_board_edge_activity_indicator(self) -> None:
        self._board_edge_activity_suspended = False
        self._reset_board_edge_activity_indicator()

    def _update_board_edge_activity_indicator(self) -> None:
        if self._board_edge_activity_suspended:
            return
        if self._latest_frame is None or self._calibration_result is None:
            self._reset_board_edge_activity_indicator()
            return
        try:
            active = self._board_edge_activity_detector.observe(
                self._latest_frame,
                self._calibration_result.mapping.camera_grid,
            )
        except (ValueError, RuntimeError, cv2.error) as error:
            self._reset_board_edge_activity_indicator()
            self._projector_status.setText(
                f"Board-edge indicator unavailable: {error}"
            )
            return
        previous_active = self._board_edge_indicator_active
        self._board_edge_indicator_active = active
        observed_at = monotonic()
        if active:
            if (
                not previous_active
                or self._board_edge_indicator_active_since is None
            ):
                self._board_edge_indicator_active_since = observed_at
                self._board_edge_indicator_last_stuck_diagnostic_at = None
            active_seconds = max(
                0.0,
                observed_at - self._board_edge_indicator_active_since,
            )
        else:
            active_seconds = (
                0.0
                if self._board_edge_indicator_active_since is None
                else max(
                    0.0,
                    observed_at - self._board_edge_indicator_active_since,
                )
            )
            self._board_edge_indicator_active_since = None
            self._board_edge_indicator_last_stuck_diagnostic_at = None
        detector = self._board_edge_activity_detector
        bounds = detector.largest_component_bounds
        details = {
            "active": active,
            "active_seconds": round(active_seconds, 3),
            "crossing_detected": detector.crossing_detected,
            "component_pixels": detector.largest_component_pixels,
            "inside_pixels": detector.largest_component_inside_pixels,
            "outside_pixels": detector.largest_component_outside_pixels,
            "outer_halo_pixels": (
                detector.largest_component_outer_halo_pixels
            ),
            "component_bounds": (
                None if bounds is None else list(bounds)
            ),
        }
        if active == previous_active:
            last_stuck = self._board_edge_indicator_last_stuck_diagnostic_at
            if (
                not active
                or active_seconds < _BOARD_EDGE_STUCK_DIAGNOSTIC_SECONDS
                or (
                    last_stuck is not None
                    and observed_at - last_stuck
                    < _BOARD_EDGE_STUCK_REPEAT_SECONDS
                )
            ):
                return
            self._board_edge_indicator_last_stuck_diagnostic_at = observed_at
            self._record_runtime_diagnostic(
                "board-edge-indicator-still-active",
                (
                    "Board-edge crossing indicator remains active after "
                    f"{active_seconds:.1f} seconds."
                ),
                details=details,
                include_images=True,
            )
            return
        message = (
            "Board-edge crossing indicator activated."
            if active
            else "Board-edge crossing indicator cleared."
        )
        self._record_runtime_diagnostic(
            (
                "board-edge-indicator-activated"
                if active
                else "board-edge-indicator-cleared"
            ),
            message,
            details=details,
            include_images=True,
        )

    def _update_obstruction_indicator(self) -> None:
        active = self._obstruction_detected
        if active == self._obstruction_indicator_active:
            return
        self._obstruction_indicator_active = active
        self._projector_window.set_edge_activity_indicator(active)

    def _obstruction_blocks(self) -> bool:
        return (
            self._latest_frame is not self._obstruction_frame
            or self._obstruction_blocking
        )

    def _request_obstruction_baseline_reset(self) -> None:
        if self._obstruction_model_path or getattr(self, "_obstruction_model_selection", ""):
            self._projector_status.setText("The selected Obstruction AI has no baseline to reset.")
            return
        self._obstruction_baseline_settling.reset()
        self._obstruction_baseline_deadline = monotonic() + _OBSTRUCTION_BASELINE_RESET_SECONDS
        self._obstruction_frame = self._latest_frame
        self._obstruction_blocking = True
        self._projector_status.setText(
            "Resetting obstruction baseline: keep hands and objects clear of the board."
        )

    def _sample_obstruction(self) -> None:
        tools = self._vision_tools
        frame = self._latest_frame
        calibration = self._calibration_result
        deadline = self._obstruction_baseline_deadline
        ai_selected = bool(self._obstruction_model_path or getattr(self, "_obstruction_model_selection", ""))
        if (
            frame is None
            or calibration is None
            or not self._camera_geometry_ready
            or self._alignment_monitor.output_mode != "black"
            or self._calibrator.active
            or self._exclusive_board_diagnostic_active
        ):
            if deadline is not None:
                self._obstruction_baseline_deadline = None
                self._projector_status.setText(
                    "Obstruction baseline not reset: requires a calibrated live camera "
                    "and normal projector output."
                )
            if ai_selected:
                self._obstruction_ai_gate.reset()
                self._obstruction_ai_observed_at = None
            elif frame is None or calibration is None or not self._camera_geometry_ready:
                tools.gameplay_obstruction.reset()
            self._obstruction_frame = frame
            self._obstruction_blocking = True
            self._obstruction_detected = False
            self._obstruction_crossing_started = None
            self._obstruction_crossing_reported = False
            return
        if ai_selected:
            CameraWindow._sample_obstruction_ai(self, frame, calibration.mapping.camera_grid)
            return
        if deadline is not None and monotonic() >= deadline:
            self._obstruction_baseline_deadline = None
            self._projector_status.setText(
                "Obstruction baseline not reset: no fresh, stable view. Clear the board area and retry."
            )
            return
        if frame is self._obstruction_frame:
            return
        self._obstruction_frame = frame
        if deadline is not None:
            grid = calibration.mapping.camera_grid
            try:
                update = self._obstruction_baseline_settling.observe(frame, grid)
                if update.state == "stable":
                    tools.gameplay_obstruction.replace_baseline(frame, grid)
            except (ValueError, RuntimeError, cv2.error) as error:
                self._obstruction_baseline_deadline = None
                self._projector_status.setText(f"Obstruction baseline not reset: {error}")
                return
            if update.state == "waiting":
                return
            self._obstruction_baseline_deadline = None
            if update.state == "timeout":
                self._projector_status.setText("Obstruction baseline not reset: no stable view.")
                return
            self._projector_status.setText("Obstruction baseline reset; normal detection resumed.")
        self._obstruction_detected = False
        self._obstruction_blocking = tools.observe_gameplay_obstruction()
        detector = tools.gameplay_obstruction.detector
        self._obstruction_detected = detector.crossing_detected
        if not detector.crossing_detected:
            self._obstruction_crossing_started = None
            self._obstruction_crossing_reported = False
            return
        now = perf_counter()
        if self._obstruction_crossing_started is None:
            self._obstruction_crossing_started = now
        if (
            not self._obstruction_crossing_reported
            and now - self._obstruction_crossing_started >= _BOARD_EDGE_STUCK_DIAGNOSTIC_SECONDS
        ):
            self._obstruction_crossing_reported = True
            self._record_runtime_diagnostic(
                "gameplay-obstruction-sustained",
                "Obstruction detector still sees an edge crossing.",
                details={
                    "bounds": detector.largest_component_bounds,
                    "inside_pixels": detector.largest_component_inside_pixels,
                    "outside_pixels": detector.largest_component_outside_pixels,
                    "outer_halo_pixels": detector.largest_component_outer_halo_pixels,
                },
                include_images=True,
            )

    def _sample_obstruction_ai(self, frame: ImageArray, grid: FloatArray) -> None:
        gate = self._obstruction_ai_gate
        now = monotonic()
        previous = self._obstruction_ai_observed_at
        if self._board_orientation_needs_detection or (
            previous is not None and (now - previous) * 1000 > OBSTRUCTION_MAX_OBSERVATION_GAP_MS
        ):
            gate.reset()
            self._obstruction_ai_observed_at = None
            self._obstruction_blocking = True
            self._obstruction_detected = False
        if self._board_orientation_needs_detection:
            self._obstruction_frame = frame
            return
        if frame is self._obstruction_frame:
            return
        self._obstruction_frame = frame
        self._obstruction_ai_observed_at = now
        detector = self._obstruction_ai
        inference_started = perf_counter()
        try:
            if detector is None:
                raise ValueError("Select an available Obstruction AI or Board-edge motion in Settings.")
            result = detector.observe(frame, grid, self._board_quarter_turns)
        except (ValueError, RuntimeError, cv2.error) as error:
            gate.reset()
            self._obstruction_blocking = True
            self._obstruction_detected = False
            self._projector_status.setText(f"Physical recognition paused: {error}")
            return
        inference_seconds = perf_counter() - inference_started
        self._obstruction_detected = result.decision == "obstructed"
        self._obstruction_blocking = gate.observe(
            result.decision,
            observed_at=now,
        )
        status = gate.latest
        self._vision_tools.observe_gameplay_ai_obstruction(
            frame,
            grid,
            result,
            blocking=self._obstruction_blocking,
            model_digest=detector.model.model_digest,
        )
        evidence = getattr(self, "_offline_move_evidence", None)
        if evidence is not None:
            if self._game_mode == "offline-game" and status is not None:
                evidence.observe(frame, result, status)
            else:
                evidence.discard()
            evidence_error = evidence.take_error()
            if evidence_error is not None:
                self._record_runtime_diagnostic(
                    "move-conclusion-evidence-failed",
                    evidence_error,
                )
        telemetry = getattr(self, "_live_gameplay_telemetry", None)
        if telemetry is not None and status is not None:
            telemetry.obstruction_observation(
                decision=result.decision,
                probability=result.probability,
                inference_seconds=inference_seconds,
                blocking=status.blocking,
                clear_count=status.clear_count,
                clear_duration_ms=status.clear_duration_ms,
                observation_gap_ms=status.observation_gap_ms,
                reset_reason=status.reset_reason,
            )

    def _timed_occupancy_tick(self) -> None:
        trial = getattr(self, "_continuous_calibration", None)
        if trial is not None and not trial.gameplay_ready:
            return
        if self._exclusive_board_diagnostic_active:
            telemetry = getattr(self, "_live_gameplay_telemetry", None)
            if telemetry is not None:
                telemetry.pause(monotonic())
            self._sample_obstruction()
            self._update_obstruction_indicator()
            return
        edge_detector = self._board_edge_activity_detector
        tracker = self._reference_move_tracker
        edge_count = edge_detector.observation_count
        tracker_count = tracker.observation_count
        started_at = perf_counter()
        obstruction_started = perf_counter()
        self._sample_obstruction()
        telemetry = getattr(self, "_live_gameplay_telemetry", None)
        if telemetry is not None:
            telemetry.processing_stage(
                "obstruction",
                perf_counter() - obstruction_started,
            )
        self._update_obstruction_indicator()
        self._update_occupancy()
        finished_at = perf_counter()
        edge_ran = edge_detector.observation_count != edge_count
        tracker_ran = tracker.observation_count != tracker_count
        latency = self._detection_timing.record_tick(
            started_at,
            finished_at,
            edge_seconds=(
                edge_detector.last_observation_seconds if edge_ran else None
            ),
            tracker_seconds=(
                tracker.last_observation_seconds if tracker_ran else None
            ),
            edge_active=edge_ran and edge_detector.active,
            tracker_state=tracker.last_state if tracker_ran else None,
        )
        if latency is not None:
            self._record_runtime_diagnostic(
                "move-detection-timing",
                (
                    f"Move accepted {latency:.2f} seconds after the last "
                    "observed motion."
                ),
                details={
                    "latency_seconds": round(latency, 3),
                    "timing": self._detection_timing.snapshot(),
                },
            )

    def _run_reference_first_gameplay_tick(self) -> bool:
        if (
            self._reset_to_start_requested
            or self._reconciliation_requested
            or self._offline_restore_requested
            or not self._piece_synchronizer.initialized
            or (
                getattr(self, "_illegal_board_change_squares", ())
                and self._game_mode == "offline-game"
                and self._lichess_game_controller is None
            )
        ):
            return False
        tracker = self._reference_move_tracker
        if (
            self._gameplay_occupancy_refresh_pending
            or not tracker.initialized
            or (
                self._game_mode != "offline-game"
                and self._lichess_game_controller is None
            )
        ):
            return False
        previous_count = tracker.observation_count
        confirmation_occupied = self._gameplay_confirmation_occupied_ui
        if confirmation_occupied is None:
            self._update_reference_move_tracking()
        else:
            self._update_reference_move_tracking(confirmation_occupied)
        if tracker.observation_count == previous_count:
            state = None
        else:
            state = tracker.last_state
        if (
            confirmation_occupied is not None
            and state not in _GAMEPLAY_OCCUPANCY_CONFIRMATION_STATES
        ):
            self._gameplay_confirmation_occupied_ui = None
        refresh_required = (
            state in _GAMEPLAY_OCCUPANCY_REFRESH_STATES
            or (
                state in _GAMEPLAY_OCCUPANCY_FALLBACK_STATES
                and self._gameplay_confirmation_occupied_ui is None
            )
            or (
                confirmation_occupied is None
                and getattr(self, "_illegal_board_change_squares", ())
                and state in ("watching", "illegal-removal", "illegal-relocation")
            )
        )
        now = monotonic()
        if refresh_required:
            self._automatic_start_probe_ready_at = (
                now + _AUTOMATIC_START_PROBE_INTERVAL_SECONDS
            )
        elif now >= self._automatic_start_probe_ready_at:
            refresh_required = True
            self._automatic_start_probe_ready_at = (
                now + _AUTOMATIC_START_PROBE_INTERVAL_SECONDS
            )
        if refresh_required:
            self._occupancy_detector.reset_observations()
            self._gameplay_occupancy_refresh_pending = True
        return True

    def _offline_clock_has_expired(self) -> bool:
        return (
            self._game_mode == "offline-game"
            and getattr(self, "_offline_clock_enabled", False)
            and self._offline_clock.snapshot().expired_player is not None
        )

    def _live_gameplay_frame(self, at: float) -> LiveGameplayTelemetry | None:
        telemetry = getattr(self, "_live_gameplay_telemetry", None)
        if telemetry is None:
            return None
        digest = self._occupancy_detector.loaded_model_digest
        frame = self._latest_frame
        if digest is None or frame is None:
            return None
        controller = self._lichess_game_controller
        if controller is not None:
            expected = controller.expected_signature
            telemetry.frame(
                model_digest=digest, mode="lichess", game=controller.game_id,
                position=controller.physical_position, frame=frame, at=at,
                expected_uci=None if expected is None else expected.uci,
            )
        elif self._game_mode == "offline-game":
            telemetry.frame(
                model_digest=digest, mode="offline", game=self._legal_game,
                position=self._piece_synchronizer.position, frame=frame, at=at,
            )
        else:
            telemetry.discard()
            return None
        return telemetry

    def _live_gameplay_tracker_update(
        self, update: ReferenceTrackerUpdate, at: float,
    ) -> LiveGameplayTelemetry | None:
        telemetry = getattr(self, "_live_gameplay_telemetry", None)
        if telemetry is None:
            return None
        tracker = getattr(self, "_reference_move_tracker", None)
        tracker_seconds = float(getattr(tracker, "last_observation_seconds", 0.0))
        if update.state in ("activity", "waiting-for-clear"):
            telemetry = CameraWindow._live_gameplay_frame(self, at)
            if telemetry is not None:
                telemetry.tracker_update(
                    update.state, at=at, seconds=tracker_seconds,
                    decision_details=update.decision_details,
                    message=update.message,
                )
                telemetry.block_frame(at)
            return None
        if update.state in (
            "uninitialized", "illegal-removal", "illegal-relocation",
            "illegal-board-change",
            "compound-correction-restored", "watching",
        ):
            telemetry.discard()
            return None
        telemetry = CameraWindow._live_gameplay_frame(self, at)
        if telemetry is not None:
            telemetry.tracker_update(
                update.state, at=at, seconds=tracker_seconds,
                decision_details=update.decision_details,
                message=update.message,
            )
            if update.state != "settling":
                telemetry.verification(
                    occupancy_used=update.occupancy_head_used,
                    colour_digest=update.colour_model_digest,
                    uncertain_colour=update.uncertain_colour_predictions,
                )
        return telemetry

    def _update_occupancy(self) -> None:
        telemetry = getattr(self, "_live_gameplay_telemetry", None)
        if telemetry is None and isinstance(self, CameraWindow):
            telemetry = self._live_gameplay_telemetry = LiveGameplayTelemetry()
        if telemetry is None:
            CameraWindow._process_occupancy(self)
            return
        started = telemetry.begin_tick()
        try:
            CameraWindow._process_occupancy(self)
        finally:
            telemetry.finish_tick(started)

    def _process_occupancy(self) -> None:
        resync_game = None
        resync_game_id = getattr(self, "_lichess_resync_game_id", None)
        if resync_game_id is None and getattr(self, "_latest_lichess_game", None) is not None:
            self._start_automatic_lichess_reconciliation()
            resync_game_id = self._lichess_resync_game_id
        if resync_game_id is not None:
            resync_game = self._lichess_resync_target()
            if resync_game is None or resync_game.game_id != resync_game_id:
                self._cancel_lichess_resync("Lichess resync cancelled: the active game changed or ended.")
                return
        confirming_correction = (
            getattr(self, "_illegal_board_change_needs_confirmation", False)
            and getattr(self, "_offline_resync_confirmation", None) is not None
        )
        camera_resync = (
            (getattr(self, "_offline_camera_paused", False) or confirming_correction)
            and self._game_mode == "offline-game"
            and self._lichess_game_controller is None
            and not self._reset_to_start_requested
        )
        if (
            self._latest_frame is None
            or self._calibration_result is None
            or self._calibrator.active
        ):
            if camera_resync:
                self._occupancy_status.setText(_OFFLINE_CAMERA_PAUSED_MESSAGE)
            return
        if not self._camera_geometry_ready:
            self._occupancy_status.setText(
                "Occupancy waiting for live camera-grid verification."
            )
            return
        if (
            self._lichess_guidance_projection_active
            or self._illegal_correction_projection_active
        ):
            self._update_board_edge_activity_indicator()
        if self._startup_offline_reference_refresh_pending:
            self._start_pending_offline_reference_refresh()
            return
        if (
            self._activate_offline_after_reset
            and not self._reset_to_start_requested
        ):
            self._reset_pieces_to_start()
            return
        if self._pending_promotion_selection is not None:
            self._update_promotion_selection()
            return
        if self._illegal_correction_projection_active:
            self._observe_illegal_correction_activity()
            return
        if self._illegal_correction_blackout_pending:
            self._occupancy_status.setText(
                "Red correction removed; waiting for projector black to "
                "settle."
            )
            return
        if self._offline_move_marking_active:
            self._occupancy_status.setText(
                "Accepted move is marked for half a second."
            )
            return
        if self._offline_move_marking_blackout_pending:
            self._observe_offline_move_marking_blackout()
            return
        if self._lichess_guidance_projection_active:
            self._observe_lichess_guidance_activity()
            return
        if self._lichess_guidance_blackout_pending:
            self._observe_lichess_guidance_blackout()
            return
        if self._reconciliation_blackout_pending:
            self._occupancy_status.setText(
                "Reconciliation marks removed; waiting for projector black "
                "to settle."
            )
            return
        if self._alignment_monitor.output_mode != "black":
            self._occupancy_status.setText(
                "Occupancy paused until the projector is black."
            )
            return
        self._detect_current_board_orientation()
        if self._board_orientation_needs_detection:
            self._occupancy_status.setText(
                "Occupancy unavailable: board orientation is unresolved."
            )
            return
        if camera_resync:
            if self._latest_frame is self._offline_resync_last_frame:
                return
            self._offline_resync_last_frame = self._latest_frame
        obstruction_blocks = self._obstruction_blocks()
        if obstruction_blocks:
            self._occupancy_detector.reset_observations()
            self._reference_move_tracker.suspend_for_obstruction()
            self._gameplay_confirmation_occupied_ui = None
            self._occupancy_status.setText(
                "Move detection waiting for a clear, settled board view."
            )
            return
        if resync_game is not None:
            if (
                monotonic() < self._lichess_resync_ready_at
                or self._latest_frame is self._lichess_resync_last_frame
            ):
                return
            self._lichess_resync_last_frame = self._latest_frame
        if resync_game is None and not camera_resync and self._run_reference_first_gameplay_tick():
            return
        telemetry = None
        observed_at = (
            monotonic()
            if getattr(self, "_live_gameplay_telemetry", None) is not None else None
        )
        occupancy_started = perf_counter()
        try:
            update = self._occupancy_detector.observe(
                self._latest_frame,
                self._calibration_result.mapping.camera_grid,
                self._board_quarter_turns,
            )
        except (ValueError, RuntimeError, cv2.error) as error:
            self._occupancy_status.setText(
                f"Occupancy unavailable: {error}"
            )
            return
        occupancy_seconds = perf_counter() - occupancy_started
        if (
            observed_at is not None
            and resync_game is None
            and not camera_resync
            and self._gameplay_occupancy_refresh_pending
            and self._reference_move_tracker.initialized
            and not self._reset_to_start_requested
            and not self._reconciliation_requested
            and not self._offline_restore_requested
            and self._pending_lichess_local_move is None
            and not CameraWindow._offline_clock_has_expired(self)
        ):
            telemetry = CameraWindow._live_gameplay_frame(self, observed_at)
        if telemetry is not None:
            telemetry.occupancy_processing(occupancy_seconds)
            telemetry.occupancy_prediction(self._occupancy_detector.latest_uncertain_predictions)
        if update.result is None:
            self._occupancy_status.setText(
                f"Occupancy stabilizing: {update.observation_count}/"
                f"{update.required_observations} observations."
            )
            return
        gameplay_refresh_completed = (
            update.state == "stable"
            and self._gameplay_occupancy_refresh_pending
        )
        if update.state == "stable":
            self._gameplay_occupancy_refresh_pending = False
            self._automatic_start_probe_ready_at = (
                monotonic() + _AUTOMATIC_START_PROBE_INTERVAL_SECONDS
            )
        if camera_resync and confirming_correction:
            if update.state == "stable":
                CameraWindow._apply_offline_board_confirmation(self, update)
            return
        if self._detect_automatic_starting_position(update):
            return
        if resync_game is not None:
            if update.state == "stable":
                self._verify_lichess_resync(resync_game, update)
            return
        occupied_ui = update.result.occupied_squares
        if (
            update.state == "stable"
            and self._piece_side_orientation_needs_detection
        ):
            try:
                orientation_changed = CameraWindow._resolve_starting_piece_side(self, occupied_ui)
            except ValueError:
                pass
            else:
                if orientation_changed:
                    self._gameplay_occupancy_refresh_pending = True
                    self._board_widget.set_occupied_squares(())
                    self._occupancy_status.setText(
                        "White side corrected; waiting for fresh occupancy."
                    )
                    return
        if camera_resync:
            if update.state == "stable" and not CameraWindow._apply_offline_board_confirmation(self, update):
                CameraWindow._verify_offline_camera_resync(self, update)
            return
        self._board_widget.set_occupied_squares(occupied_ui, observed_colours=update.result.piece_colours)
        if update.state == "stable":
            stable_occupied = occupied_ui
            previous_ai_occupied = self._latest_stable_occupied_ui
            self._latest_stable_occupied_ui = stable_occupied
            if (
                self._game_mode == "diagnostic"
                and previous_ai_occupied is not None
            ):
                removed = previous_ai_occupied - stable_occupied
                added = stable_occupied - previous_ai_occupied
                if len(removed) == 1 and len(added) == 1:
                    self._board_widget.set_last_move(
                        (next(iter(removed)), next(iter(added)))
                    )
            if self._reset_to_start_requested:
                self._complete_starting_position_reset(stable_occupied)
                return
            if self._reconciliation_requested:
                if _RECONCILIATION_ENABLED:
                    self._update_physical_reconciliation(stable_occupied)
                    return
                self._cancel_disabled_reconciliation()
            if self._offline_restore_requested:
                self._update_offline_position_restore(stable_occupied)
                return
            if not self._piece_synchronizer.initialized:
                position_update = self._piece_synchronizer.observe(
                    stable_occupied,
                )
                self._board_widget.set_pieces(position_update.position)
                self._persist_piece_position(position_update.position)
                self._reconcile_button.setEnabled(
                    _RECONCILIATION_ENABLED
                    and self._piece_synchronizer.initialized
                )
                self._piece_status.setText(position_update.message)
            if self._ensure_offline_move_reference(stable_occupied):
                return
        if update.state == "stabilizing":
            self._occupancy_status.setText(
                f"Occupancy provisional "
                f"({update.observation_count}/"
                f"{update.required_observations}): "
                f"{update.result.occupied_count} occupied, "
                f"{update.result.empty_count} empty."
            )
        else:
            self._occupancy_status.setText(
                f"Occupancy stable: {update.result.occupied_count} occupied, "
                f"{update.result.empty_count} empty."
            )
        if (
            self._reference_move_tracker.initialized
            and not self._piece_side_orientation_needs_detection
            and not self._reset_to_start_requested
            and not self._reconciliation_requested
            and not self._offline_restore_requested
        ):
            if gameplay_refresh_completed:
                self._gameplay_confirmation_occupied_ui = occupied_ui
            if getattr(self, "_illegal_board_change_squares", ()):
                self._update_reference_move_tracking(
                    occupied_ui,
                    complete_occupancy=update.state == "stable" and not update.result.unknown_count,
                )
            else:
                self._update_reference_move_tracking(occupied_ui)

    def _ensure_offline_move_reference(
        self,
        stable_occupied: frozenset[tuple[int, int]],
    ) -> bool:
        if (
            self._game_mode != "offline-game"
            or self._lichess_game_controller is not None
            or not self._piece_synchronizer.initialized
            or self._reference_move_tracker.initialized
        ):
            return False
        expected = frozenset(self._piece_synchronizer.position)
        if stable_occupied != expected:
            names = ", ".join(
                square_name(square)
                for square in sorted(stable_occupied ^ expected)
            )
            self._occupancy_status.setText(
                "Move tracking paused: physical occupancy does not match "
                "the saved Offline position."
            )
            self._piece_status.setText(
                "Restore the accepted Offline position before moving; "
                f"check {names}."
            )
            return True
        frame = self._latest_frame
        calibration = self._calibration_result
        if frame is None or calibration is None:
            self._occupancy_status.setText(
                "Move tracking paused: a calibrated camera frame is "
                "unavailable."
            )
            return True
        self._reference_move_tracker.set_reference(
            frame,
            calibration.mapping.camera_grid,
            self._board_quarter_turns,
        )
        self._persist_move_reference()
        self._occupancy_status.setText(
            "Reference image established; watching for board activity."
        )
        self._board_widget.set_occupied_squares(stable_occupied)
        return True

    def _detect_automatic_starting_position(
        self,
        update: OccupancyUpdate,
        *,
        model_threshold: float | None = None,
    ) -> bool:
        if update.result is None:
            return False
        observed_occupied = update.result.occupied_squares
        starting_occupied = starting_occupied_squares()
        if observed_occupied != starting_occupied:
            missing = starting_occupied - observed_occupied
            unexpected = observed_occupied - starting_occupied
            if (
                update.state != "stable"
                or len(missing) != 1
                or unexpected
            ):
                return False
            missing_square = next(iter(missing))
            weak_threshold = (
                (
                    self._occupancy_detector.model.occupancy_threshold
                    if model_threshold is None
                    else model_threshold
                )
                * _AUTOMATIC_START_WEAK_OCCUPANCY_RATIO
            )
            if float(update.result.scores[missing_square]) < weak_threshold:
                return False
        starting_game = LegalGame()
        controller = self._lichess_game_controller
        lichess_at_start = (
            controller is not None
            and controller.server_fen == starting_game.fen
            and not controller.server_moves
            and controller.physical_position == starting_game.position
        )
        already_at_start = (
            lichess_at_start
            or (
                controller is None
                and self._game_mode == "offline-game"
                and self._legal_game.fen == starting_game.fen
                and self._piece_synchronizer.position == starting_game.position
            )
        ) and not self._piece_side_orientation_needs_detection
        if update.state != "stable":
            if already_at_start:
                return False
            self._piece_status.setText(
                "Starting position detected; confirming stability "
                f"({update.observation_count}/"
                f"{update.required_observations})."
            )
            return True
        try:
            orientation_changed = CameraWindow._resolve_starting_piece_side(self, observed_occupied)
        except ValueError as error:
            self._gameplay_occupancy_refresh_pending = True
            self._piece_status.setText(
                "Standard starting occupancy detected, but the White "
                f"side is unresolved: {error}"
            )
            return True
        if already_at_start and not orientation_changed:
            return False
        if lichess_at_start:
            return orientation_changed
        if controller is not None:
            self._disconnect_lichess_for_starting_position()
        if getattr(self, "_pending_promotion_selection", None) is not None:
            self._fail_promotion_selection("Promotion cancelled by starting-position reset.")
        self._activate_offline_after_reset = True
        self._automatic_start_reset_recovery = False
        self._complete_starting_position_reset(starting_occupied)
        self._piece_status.setText(
            "Starting position detected automatically; Offline game ready. "
            "White to move."
        )
        return True

    def _disconnect_lichess_for_starting_position(self) -> None:
        if self._lichess_worker is not None and not self._lichess_disconnect_requested:
            self._toggle_lichess_connection()
        self._lichess_game_controller = None
        self._latest_lichess_game = None
        self._latest_lichess_state = None
        self._last_projected_lichess_uci = None
        self._clear_pending_lichess_local_move()
        self._cancel_lichess_guidance_activity()
        self._board_widget.set_guidance_move(None)
        self._lichess_sync_status.setText("Lichess disconnected locally for starting-position reset.")
        self._clear_lichess_game_information()
        self._refresh_lichess_layout()

    def _resolve_starting_piece_side(
        self, occupied_ui: frozenset[tuple[int, int]],
    ) -> bool:
        frame = self._latest_frame
        calibration = self._calibration_result
        if frame is None or calibration is None:
            raise ValueError("White-side detection requires a calibrated frame.")
        previous_turns = self._board_quarter_turns
        was_unresolved = self._piece_side_orientation_needs_detection
        camera_squares = frozenset(
            rotate_square(row, column, previous_turns) for row, column in occupied_ui
        )
        turns = detect_starting_position_orientation(
            frame, calibration.mapping.camera_grid, camera_squares, previous_turns,
        )
        self._board_quarter_turns = turns
        self._piece_side_orientation_needs_detection = False
        if turns != previous_turns:
            self._occupancy_detector.reset_observations()
            self._latest_stable_occupied_ui = None
            self._gameplay_confirmation_occupied_ui = None
        if was_unresolved or turns != previous_turns:
            self._settings.setValue(_BOARD_ORIENTATION_SETTING, turns)
            self._settings.sync()
            self._refresh_pending_lichess_guidance()
        return turns != previous_turns

    def _update_reference_move_tracking(
        self,
        settled_occupied_squares: frozenset[tuple[int, int]] | None = None,
        *,
        complete_occupancy: bool = False,
    ) -> None:
        if self._latest_frame is None or self._calibration_result is None:
            return
        if self._pending_lichess_local_move is not None:
            return
        if CameraWindow._offline_clock_has_expired(self):
            return
        lichess_controller = self._lichess_game_controller
        lichess_signature = (
            None
            if lichess_controller is None
            else lichess_controller.expected_signature
        )
        tracking_position = (
            self._piece_synchronizer.position
            if lichess_controller is None
            else lichess_controller.physical_position
        )
        offline_signatures = self._legal_game.physical_move_signatures
        compound_candidates = (
            ()
            if lichess_controller is None or lichess_signature is None
            else tuple(
                candidate
                for candidate in lichess_controller.compound_move_candidates
                if (
                    self._promotion_mode == "auto-queen"
                    or candidate.reply_signature.kind
                    not in ("promotion", "capture-promotion")
                )
            )
        )
        if (
            lichess_controller is None
            and self._game_mode == "offline-game"
            and getattr(self, "_offline_turn_inference_pending", False)
        ):
            pending_games = self._pending_offline_games
            if pending_games is None:
                pending_games = _inferred_offline_games(tracking_position)
                self._pending_offline_games = pending_games
            offline_signatures = tuple(
                signature
                for game in pending_games
                for signature in game.physical_move_signatures
            )
        observed_at = (
            monotonic()
            if getattr(self, "_live_gameplay_telemetry", None) is not None else 0.0
        )
        evidence = getattr(self, "_offline_move_evidence", None)
        evidence_reference = self._reference_move_tracker.reference
        if (
            evidence is not None
            and evidence_reference is not None
            and self._game_mode == "offline-game"
            and self._obstruction_ai is not None
        ):
            evidence.set_context(
                reference=evidence_reference,
                camera_grid=self._calibration_result.mapping.camera_grid,
                board_quarter_turns=self._board_quarter_turns,
                fen=self._legal_game.fen,
                model_digest=self._obstruction_ai.model.model_digest,
            )
        try:
            update = self._reference_move_tracker.observe(
                self._latest_frame,
                self._calibration_result.mapping.camera_grid,
                self._board_quarter_turns,
                tracking_position,
                (
                    (lichess_signature,)
                    if lichess_signature is not None
                    else lichess_controller.local_move_signatures
                    if lichess_controller is not None
                    else offline_signatures
                    if self._game_mode == "offline-game"
                    else ()
                ),
                required_signature=lichess_signature,
                compound_signatures=tuple(
                    candidate.verification_signature
                    for candidate in compound_candidates
                ),
                allow_destination_inference=(
                    lichess_controller is None
                    and self._game_mode == "offline-game"
                ),
                settled_occupied_squares=settled_occupied_squares,
            )
        except (ValueError, cv2.error) as error:
            self._occupancy_status.setText(
                f"Reference tracking unavailable: {error}"
            )
            return
        if evidence is not None:
            evidence.tracker_update(update)
        rejected_move = self._last_rejected_move
        rejected_squares = getattr(self, "_illegal_board_change_squares", ())
        offline_correction_candidate = (
            bool(rejected_squares)
            and lichess_controller is None
            and self._game_mode == "offline-game"
            and update.state == "accepted"
            and update.move is not None
        )
        correction_redirect = False
        if offline_correction_candidate and complete_occupancy and update.move is not None:
            correction_game = CameraWindow._offline_correction_game(self, update.move)
            if correction_game.position == tracking_position:
                correction_redirect = any(
                    settled_occupied_squares == (
                        frozenset(tracking_position)
                        - {change.square for change in signature.changes if change.after is None}
                        | {change.square for change in signature.changes if change.after is not None}
                    )
                    for signature in correction_game.legal_move_signatures
                    if (signature.source, signature.destination) == update.move
                )
        telemetry = CameraWindow._live_gameplay_tracker_update(self, update, observed_at)
        blocked_redirect_message = (
            "Move not accepted: the resulting board has not been verified."
            if offline_correction_candidate and not correction_redirect else None
        )
        status_message = blocked_redirect_message or _reference_tracking_status_message(update)
        if status_message is not None:
            self._occupancy_status.setText(status_message)
        if update.state != self._last_runtime_tracker_state:
            self._last_runtime_tracker_state = update.state
            if update.state in {
                "accepted",
                "compound-accepted",
                "compound-correction",
                "compound-correction-restored",
                "ambiguous",
                "illegal-removal",
                "illegal-relocation",
                "illegal-board-change",
                "pending-capture",
                "pending-castling",
                "pending-en-passant",
            }:
                self._record_runtime_diagnostic(
                    "reference-tracker",
                    blocked_redirect_message or update.message,
                    tracker_update=update,
                    include_images=True,
                )
        if not rejected_squares:
            self._restore_pending_lichess_guidance_after_no_change(update)
        if rejected_squares:
            correction_restored = (
                update.state == "watching"
                and settled_occupied_squares == frozenset(tracking_position)
            )
        else:
            correction_restored = (
                rejected_move is not None
                and self._reference_move_tracker.rejected_move_is_restored(update, rejected_move)
            )
        if correction_restored:
            try:
                self._reference_move_tracker.set_reference(
                    self._latest_frame,
                    self._calibration_result.mapping.camera_grid,
                    self._board_quarter_turns,
                )
            except (ValueError, cv2.error) as error:
                self._occupancy_status.setText(f"Could not replace the correction reference: {error}")
                return
            self._board_widget.set_illegal_source(None)
            self._board_widget.set_reconciliation_squares(())
            restored_move = self._last_rejected_move
            CameraWindow._clear_rejected_move(self)
            self._illegal_correction_last_projected_move = None
            self._resume_board_edge_activity_indicator()
            self._occupancy_status.setText(
                "Board matches the accepted reference."
            )
            self._record_runtime_diagnostic(
                "illegal-correction-restored",
                "Physical board restored to the accepted reference.",
                details={
                    "move": (
                        None
                        if restored_move is None
                        else [
                            square_name(restored_move[0]),
                            square_name(restored_move[1]),
                        ]
                    ),
                    "generation": self._illegal_correction_generation,
                    "squares": [square_name(square) for square in rejected_squares],
                },
                tracker_update=update,
                include_images=True,
            )
            self._persist_move_reference()
            if telemetry is not None:
                telemetry.discard(
                    reason="illegal-correction-restored",
                    at=monotonic(),
                )
            if (
                lichess_controller is not None
                and lichess_controller.state == "correction"
            ):
                synchronization = (
                    lichess_controller.note_correction_restored()
                )
                self._piece_status.setText(synchronization.message)
                self._lichess_sync_status.setText(
                    synchronization.message
                )
                self._last_projected_lichess_uci = None
                self._update_lichess_synchronization_projection()
                self._record_runtime_diagnostic(
                    "lichess-correction-restored",
                    synchronization.message,
                    include_images=True,
                )
            else:
                self._piece_status.setText(
                    _accepted_position_message(self._legal_game)
                )
        if update.state == "illegal-board-change" and update.correction_squares:
            self._reference_move_tracker.reset_activity()
            self._last_rejected_move = None
            self._illegal_board_change_squares = update.correction_squares
            self._illegal_board_change_needs_confirmation = False
            self._illegal_move_clock_player = (
                self._legal_game.status.turn if lichess_controller is None
                else lichess_controller.physical_turn
            )
            self._board_widget.set_illegal_source(None)
            self._board_widget.set_guidance_move(None)
            self._board_widget.set_reconciliation_squares(update.correction_squares)
            self._piece_status.setText("Illegal board change. Restore all squares marked in red.")
            self._project_illegal_correction_squares(
                update.correction_squares,
                vacated_squares=tuple(
                    square for square in update.correction_squares if square in tracking_position
                ),
            )
            return
        if rejected_squares and not (correction_restored or correction_redirect):
            needs_confirmation = getattr(self, "_illegal_board_change_needs_confirmation", False)
            if (
                complete_occupancy
                and update.state == "ambiguous"
                and lichess_controller is None
                and self._game_mode == "offline-game"
                and tracking_position == self._legal_game.position
                and settled_occupied_squares == frozenset(tracking_position)
            ):
                if not needs_confirmation:
                    self._illegal_board_change_needs_confirmation = True
                    self._board_widget.set_reconciliation_squares(())
                    self._resume_board_edge_activity_indicator()
                    self._record_runtime_diagnostic(
                        "illegal-correction-confirmation-needed",
                        "Occupancy matches the accepted position; the visual reference does not.",
                        tracker_update=update,
                        include_images=True,
                    )
                self._piece_status.setText(_OFFLINE_CORRECTION_CONFIRMATION_MESSAGE)
                return
            if (
                settled_occupied_squares is not None and update.change_scores is not None
                and update.state not in ("waiting-for-clear", "candidate", "settling")
            ):
                if needs_confirmation:
                    if not complete_occupancy or settled_occupied_squares == frozenset(tracking_position):
                        return
                    self._illegal_board_change_needs_confirmation = False
                    self._board_widget.set_reconciliation_squares(rejected_squares)
                    self._piece_status.setText("Illegal board change. Restore all squares marked in red.")
                self._project_illegal_correction_squares(
                    rejected_squares,
                    vacated_squares=tuple(
                        square for square in rejected_squares
                        if square in tracking_position and square not in settled_occupied_squares
                    ),
                )
            return
        if rejected_squares:
            self._restore_pending_lichess_guidance_after_no_change(update)
        if update.state == "compound-correction-restored":
            try:
                self._reference_move_tracker.commit_compound_correction_reference()
            except ValueError as error:
                self._piece_status.setText(
                    f"Compound correction could not be committed: {error}"
                )
                return
            self._board_widget.set_illegal_source(None)
            self._board_widget.set_reconciliation_squares(())
            self._board_widget.set_guidance_move(None)
            CameraWindow._clear_rejected_move(self)
            self._illegal_correction_last_projected_move = None
            self._persist_move_reference()
            self._resume_board_edge_activity_indicator()
            message = (
                "Incorrect local reply was undone. The opponent move is "
                "accepted; make a legal local move."
            )
            self._piece_status.setText(message)
            self._lichess_sync_status.setText(message)
            self._record_runtime_diagnostic(
                "lichess-compound-correction-restored",
                message,
                tracker_update=update,
                include_images=True,
            )
            return
        if (
            update.state == "compound-correction"
            and update.correction_moves
            and update.correction_squares
            and lichess_controller is not None
        ):
            if (
                update.opponent_move_proven
                and lichess_signature is not None
            ):
                opponent_result = lichess_controller.pending_result
                if opponent_result is None:
                    self._piece_status.setText(
                        "The proven opponent move cannot be committed."
                    )
                    return
                expected_move = (
                    lichess_signature.source,
                    lichess_signature.destination,
                )
                previous_position = self._piece_synchronizer.position
                try:
                    position_update = (
                        self._piece_synchronizer.accept_authoritative_move(
                            expected_move[0],
                            expected_move[1],
                            opponent_result.position,
                        )
                    )
                    synchronization = (
                        lichess_controller.confirm_expected_move(
                            expected_move
                        )
                    )
                except ValueError as error:
                    self._piece_synchronizer.restore(previous_position)
                    self._piece_status.setText(
                        f"Proven opponent move could not be committed: "
                        f"{error}"
                    )
                    return
                if telemetry is not None:
                    telemetry.accept(
                        lichess_signature.kind, at=monotonic(),
                        uci=opponent_result.uci, san=opponent_result.san,
                    )
                self._board_widget.set_pieces(position_update.position)
                self._board_widget.set_occupied_squares(
                    position_update.position
                )
                if telemetry is not None:
                    telemetry.mark_ui_updated(at=monotonic())
                self._board_widget.set_last_move(expected_move)
                self._persist_piece_position(position_update.position)
                self._lichess_sync_status.setText(synchronization.message)
                self._last_projected_lichess_uci = None
            self._reference_move_tracker.reset_activity()
            self._last_rejected_move = update.correction_moves[-1]
            self._illegal_move_clock_player = None
            self._board_widget.set_illegal_source(None)
            self._board_widget.set_guidance_move(None)
            self._board_widget.set_reconciliation_squares(
                update.correction_squares
            )
            message = (
                "Opponent move accepted. Undo the incorrect local reply "
                "marked in red."
                if update.opponent_move_proven
                else "Opponent move is incorrect. Restore both relocations "
                "marked in red."
            )
            self._piece_status.setText(message)
            self._lichess_sync_status.setText(message)
            self._record_runtime_diagnostic(
                "lichess-compound-correction",
                message,
                tracker_update=update,
                details={
                    "opponent_move_proven": update.opponent_move_proven,
                    "correction_squares": [
                        square_name(square)
                        for square in update.correction_squares
                    ],
                },
                include_images=True,
            )
            self._project_illegal_correction_squares(
                update.correction_squares
            )
            if telemetry is not None:
                telemetry.discard()
            return
        if update.state == "illegal-removal" and update.move is not None:
            if lichess_controller is not None:
                if lichess_signature is not None:
                    lichess_controller.confirm_expected_move(update.move)
                self._reject_unconfirmed_lichess_move(update.move)
                return
            square = update.move[0]
            self._reference_move_tracker.reset_activity()
            self._last_rejected_move = update.move
            self._board_widget.set_illegal_source(square)
            correction_game = CameraWindow._offline_correction_game(
                self,
                update.move,
            )
            self._illegal_move_clock_player = correction_game.status.turn
            self._piece_status.setText(
                _illegal_correction_message(update.move, correction_game)
            )
            self._project_illegal_move_correction(update.move)
            return
        if update.state == "illegal-relocation" and update.move is not None:
            self._reference_move_tracker.reset_activity()
            self._last_rejected_move = update.move
            self._board_widget.set_illegal_source(update.move[0])
            correction_game = CameraWindow._offline_correction_game(
                self,
                update.move,
            )
            self._illegal_move_clock_player = (
                correction_game.status.turn
                if lichess_controller is None
                else CameraWindow._illegal_lichess_move_player(lichess_controller, update.move)
            )
            self._piece_status.setText(
                _illegal_correction_message(update.move, correction_game)
            )
            self._project_illegal_move_correction(update.move)
            return
        if (
            update.state == "compound-accepted"
            and update.move is not None
            and update.compound_uci is not None
            and lichess_controller is not None
        ):
            candidate = next(
                (
                    item
                    for item in compound_candidates
                    if item.reply_signature.uci == update.compound_uci
                ),
                None,
            )
            if candidate is None:
                if telemetry is not None:
                    telemetry.discard()
                self._reference_move_tracker.reset_activity()
                synchronization = lichess_controller.require_reconciliation(
                    "The verified compound Lichess reply is no longer "
                    "available."
                )
                self._piece_status.setText(synchronization.message)
                self._lichess_sync_status.setText(synchronization.message)
                return
            CameraWindow._submit_live_tracked_lichess_move(
                self,
                telemetry,
                "compound",
                update.move,
                candidate.reply_signature.uci,
                candidate.final_result,
                compound_candidate=candidate,
            )
            return
        if update.state != "accepted" or update.move is None:
            return
        source, destination = update.move
        legal_move: LegalMoveResult | None = None
        move_kind = "ordinary"
        offline_move_game: LegalGame | None = None
        offline_evidence_fen: str | None = None
        inferred_offline_turn = False
        lichess_pending = (
            lichess_controller is not None
            and lichess_signature is not None
        )
        if lichess_controller is not None and not lichess_pending:
            local_signature = next(
                (
                    signature
                    for signature in lichess_controller.local_move_signatures
                    if (
                        signature.source,
                        signature.destination,
                    )
                    == update.move
                ),
                None,
            )
            if (
                self._promotion_mode == "select-promoted-piece"
                and local_signature is not None
                and local_signature.kind
                in ("promotion", "capture-promotion")
            ):
                self._start_promotion_selection(update.move)
                return
            try:
                uci, legal_move = lichess_controller.prepare_local_move(
                    update.move
                )
            except ValueError:
                if telemetry is not None:
                    telemetry.discard()
                self._reject_unconfirmed_lichess_move(update.move)
                return
            CameraWindow._submit_live_tracked_lichess_move(
                self,
                telemetry,
                local_signature.kind if local_signature is not None else move_kind,
                update.move,
                uci,
                legal_move,
            )
            return
        if lichess_pending:
            move_kind = lichess_signature.kind
            expected_move = (
                lichess_signature.source,
                lichess_signature.destination,
            )
            if update.move != expected_move:
                lichess_controller.confirm_expected_move(update.move)
                self._reject_unconfirmed_lichess_move(update.move)
                return
            legal_move = lichess_controller.pending_result
            if legal_move is None:
                self._lichess_sync_status.setText(
                    "The pending Lichess move cannot be applied physically."
                )
                return
        elif self._game_mode == "offline-game":
            offline_move_game = self._legal_game
            if getattr(self, "_offline_turn_inference_pending", False):
                inferred_game = _inferred_offline_game_for_source(
                    tracking_position,
                    source,
                )
                if inferred_game is not None:
                    offline_move_game = inferred_game
                    inferred_offline_turn = True
            offline_evidence_fen = offline_move_game.fen
            local_signature = next(
                (
                    signature
                    for signature in offline_move_game.legal_move_signatures
                    if (
                        signature.source,
                        signature.destination,
                    )
                    == update.move
                ),
                None,
            )
            if local_signature is not None:
                move_kind = local_signature.kind
            if (
                self._promotion_mode == "select-promoted-piece"
                and local_signature is not None
                and local_signature.kind
                in ("promotion", "capture-promotion")
            ):
                if inferred_offline_turn:
                    self._legal_game = offline_move_game
                    if telemetry is not None:
                        telemetry.adopt_offline_game(offline_move_game)
                self._start_promotion_selection(update.move)
                return
            try:
                legal_move = offline_move_game.apply_move(
                    source,
                    destination,
                )
            except ValueError as error:
                if telemetry is not None:
                    telemetry.discard()
                self._reference_move_tracker.reset_activity()
                self._last_rejected_move = update.move
                self._illegal_move_clock_player = offline_move_game.status.turn
                self._board_widget.set_illegal_source(source)
                self._piece_status.setText(
                    _illegal_correction_message(
                        update.move,
                        offline_move_game,
                    )
                )
                self._project_illegal_move_correction(update.move)
                return
        previous_position = self._piece_synchronizer.position
        try:
            if legal_move is None:
                position_update = self._piece_synchronizer.accept_move(
                    source,
                    destination,
                )
            else:
                position_update = (
                    self._piece_synchronizer.accept_authoritative_move(
                        source,
                        destination,
                        legal_move.position,
                    )
                )
            obstruction_ai = getattr(self, "_obstruction_ai", None)
            if (
                legal_move is not None
                and offline_evidence_fen is not None
                and obstruction_ai is not None
            ):
                evidence = getattr(self, "_offline_move_evidence", None)
                reference = self._reference_move_tracker.reference
                if evidence is not None and reference is not None:
                    evidence.replace_context(
                        reference=reference,
                        camera_grid=(
                            self._calibration_result.mapping.camera_grid
                        ),
                        board_quarter_turns=self._board_quarter_turns,
                        fen=offline_evidence_fen,
                        model_digest=obstruction_ai.model.model_digest,
                    )
                    queued = evidence.accept(
                        accepted_uci=legal_move.uci,
                        post_move_occupied_squares=frozenset(
                            legal_move.position
                        ),
                    )
                    if not queued:
                        evidence_error = evidence.take_error()
                        if evidence_error is not None:
                            self._record_runtime_diagnostic(
                                "move-conclusion-evidence-failed",
                                evidence_error,
                            )
            self._reference_move_tracker.commit_accepted(update.move)
        except ValueError as error:
            if telemetry is not None:
                telemetry.discard()
            self._piece_synchronizer.restore(previous_position)
            if offline_move_game is not None and legal_move is not None:
                offline_move_game.rollback()
            self._reference_move_tracker.reset_activity()
            self._piece_status.setText(
                f"Reference move rejected: {error}"
            )
            return
        if inferred_offline_turn and offline_move_game is not None:
            self._legal_game = offline_move_game
            if telemetry is not None:
                telemetry.adopt_offline_game(offline_move_game)
            self._offline_turn_inference_pending = False
            self._pending_offline_games = None
        if telemetry is not None:
            telemetry.accept(
                move_kind, at=monotonic(),
                uci=None if legal_move is None else legal_move.uci,
                san=None if legal_move is None else legal_move.san,
            )
        self._board_widget.set_pieces(position_update.position)
        self._board_widget.set_occupied_squares(position_update.position)
        if telemetry is not None:
            telemetry.mark_ui_updated(at=monotonic())
        if not lichess_pending and legal_move is not None:
            self._project_offline_accepted_move(update.move)
        self._board_widget.set_illegal_source(None)
        self._board_widget.set_guidance_move(None)
        if correction_redirect:
            self._board_widget.set_reconciliation_squares(())
        CameraWindow._clear_rejected_move(self)
        self._illegal_correction_last_projected_move = None
        self._board_widget.set_last_move(update.move)
        self._persist_piece_position(position_update.position)
        self._persist_move_reference()
        vision_move_accepted(
            self,
            previous_position,
            position_update.position,
            finished=(
                legal_move is not None
                and legal_move.status.is_game_over
            ),
        )
        if lichess_pending and lichess_controller is not None:
            synchronization = lichess_controller.confirm_expected_move(
                update.move
            )
            self._lichess_sync_status.setText(synchronization.message)
            self._piece_status.setText(synchronization.message)
            self._last_projected_lichess_uci = None
            self._update_lichess_synchronization_projection()
            self._record_runtime_diagnostic(
                "lichess-physical-move-confirmed",
                synchronization.message,
                include_images=True,
            )
        elif legal_move is None:
            self._piece_status.setText(position_update.message)
        else:
            offline_clock_move_accepted = getattr(
                self, "_offline_clock_move_accepted", None
            )
            if offline_clock_move_accepted is not None:
                offline_clock_move_accepted()
            self._persist_game_state()
            self._update_turn_indicator()
            self._piece_status.setText(
                f"Legal move {legal_move.san} accepted; "
                f"{legal_move.status.turn} to move."
            )
        if not lichess_pending and legal_move is None:
            self._project_accepted_move(update.move)

    def _offline_correction_game(
        self,
        move: tuple[tuple[int, int], tuple[int, int]],
    ) -> LegalGame:
        if not getattr(self, "_offline_turn_inference_pending", False):
            return self._legal_game
        return (
            _inferred_offline_game_for_source(
                self._piece_synchronizer.position,
                move[0],
            )
            or self._legal_game
        )

    def _start_promotion_selection(
        self,
        move: tuple[tuple[int, int], tuple[int, int]],
    ) -> None:
        if self._latest_frame is None or self._calibration_result is None:
            self._fail_promotion_selection(
                "Promotion selection requires a calibrated camera frame."
            )
            return
        try:
            edge = _physical_promotion_edge(
                move,
                self._board_quarter_turns,
            )
        except ValueError as error:
            self._fail_promotion_selection(
                str(error)
            )
            return
        polygons = promotion_choice_polygons(
            self._calibration_result.mapping.camera_grid,
            edge,
        )
        try:
            validate_promotion_polygons(
                polygons,
                self._latest_frame.shape[1],
                self._latest_frame.shape[0],
            )
        except ValueError as error:
            self._fail_promotion_selection(str(error))
            return
        self._pending_promotion_selection = _PendingPromotionSelection(
            move,
            edge,
            polygons,
            self._latest_frame.copy(),
            quiet_probe_available=True,
        )
        telemetry = getattr(self, "_live_gameplay_telemetry", None)
        if telemetry is not None:
            telemetry.start_promotion_selection(monotonic())
        self._show_promotion_choices()

    def _update_promotion_selection(self) -> None:
        selection = self._pending_promotion_selection
        if (
            selection is None
            or self._latest_frame is None
            or self._calibration_result is None
        ):
            return
        if selection.stage == "verifying":
            self._verify_promotion_replacement()
            return
        if selection.stage.endswith("-blackout"):
            self._occupancy_status.setText(
                "Promotion projector is black; waiting for clean evidence."
            )
            if selection.blackout_ready:
                self._finish_promotion_blackout(selection.generation)
            return
        if self._latest_frame is selection.last_manipulation_frame:
            return
        selection.last_manipulation_frame = self._latest_frame
        activity_polygons = selection.camera_polygons
        if selection.piece is not None:
            physical_destination = self._physical_board_square(
                *selection.move[1]
            )
            destination_polygon = square_polygons(
                self._calibration_result.mapping.camera_grid
            )[
                physical_destination[0] * 8
                + physical_destination[1]
            ]
            activity_polygons = np.concatenate(
                (
                    activity_polygons,
                    destination_polygon[np.newaxis, :, :],
                ),
                axis=0,
            )
        try:
            settled = self._promotion_activity_detector.observe(
                self._latest_frame,
                activity_polygons,
                allow_quiet_probe=(
                    selection.quiet_probe_available
                ),
            )
        except (ValueError, cv2.error) as error:
            self._fail_promotion_selection(
                f"Promotion hand detection failed: {error}"
            )
            return
        if not settled:
            self._occupancy_status.setText(
                "Promotion choices remain projected during manipulation."
            )
            return
        selection.generation += 1
        generation = selection.generation
        selection.stage = f"{selection.stage}-blackout"
        selection.quiet_probe_available = False
        selection.blackout_frame = self._latest_frame
        selection.blackout_ready = False
        self._occupancy_detector.reset_observations()
        self._projector_window.show_black()
        self._alignment_monitor.set_black()
        self._projector_status.setText(
            "Promotion manipulation settled; projector is black."
        )
        QTimer.singleShot(
            1000,
            lambda: self._finish_promotion_blackout(generation),
        )

    def _finish_promotion_blackout(self, generation: int) -> None:
        selection = self._pending_promotion_selection
        if (
            selection is None
            or selection.generation != generation
            or self._latest_frame is None
        ):
            return
        selection.blackout_ready = True
        if self._latest_frame is selection.blackout_frame:
            return
        selection.blackout_frame = self._latest_frame
        if self._obstruction_blocks():
            self._occupancy_detector.reset_observations()
            return
        if selection.stage == "manual-blackout":
            CameraWindow._finish_manual_promotion(self, selection)
            return
        if self._check_start_during_promotion_blackout():
            return
        selection.blackout_ready = False
        if selection.stage in ("choices-blackout", "confirmation-blackout"):
            try:
                observation = observe_promotion_choices(
                    selection.reference_frame,
                    self._latest_frame,
                    selection.camera_polygons,
                )
            except (ValueError, cv2.error) as error:
                self._fail_promotion_selection(
                    f"Promotion choice detection failed: {error}"
                )
                return
            self._record_runtime_diagnostic(
                "promotion-choice-measured",
                "Measured the four promotion choice regions.",
                details={
                    "stage": selection.stage,
                    "scores": dict(zip(PROMOTION_CHOICES, observation.changed_fractions, strict=True)),
                    "occupied_choices": observation.occupied_choices,
                },
            )
        else:
            return
        if selection.stage == "choices-blackout":
            piece = observation.selected_piece
            if piece is None:
                self._show_promotion_choices(
                    "No unambiguous promotion choice was detected."
                )
                return
            selection.piece = piece
            selection.quiet_probe_available = True
            self._show_promotion_confirmation()
            return
        if selection.stage == "confirmation-blackout":
            if observation.selected_piece is not None:
                selection.quiet_probe_available = observation.selected_piece != selection.piece
                selection.piece = observation.selected_piece
                self._show_promotion_confirmation()
                return
            if observation.occupied_choices:
                self._show_promotion_confirmation(
                    "Multiple promotion choices were detected."
                )
                return
            selection.stage = "verifying"
            self._promotion_activity_detector.reset()
            self._reference_move_tracker.reset_activity()
            self._projector_status.setText(
                "Projector is black; verifying promotion replacement."
            )

    def _check_start_during_promotion_blackout(self) -> bool:
        calibration = self._calibration_result
        frame = self._latest_frame
        if calibration is None or frame is None:
            self._fail_promotion_selection("Promotion lost its calibrated camera view.")
            return True
        try:
            occupancy = self._occupancy_detector.observe(
                frame, calibration.mapping.camera_grid, self._board_quarter_turns,
            )
        except (ValueError, RuntimeError, cv2.error) as error:
            self._fail_promotion_selection(f"Promotion occupancy verification failed: {error}")
            return True
        return self._detect_automatic_starting_position(occupancy) or occupancy.state != "stable"

    def _show_promotion_choices(self, reason: str | None = None) -> None:
        selection = self._pending_promotion_selection
        if selection is None:
            return
        if not self._open_projector():
            self._fail_promotion_selection(
                "Promotion selection requires a calibrated projector."
            )
            return
        try:
            self._projector_window.show_promotion_choices(selection.edge)
        except (RuntimeError, ValueError) as error:
            self._fail_promotion_selection(
                f"Promotion choices cannot be projected: {error}"
            )
            return
        selection.stage = "choices"
        selection.piece = None
        self._promotion_activity_detector.reset()
        self._alignment_monitor.set_paused("promotion choices")
        message = (
            "Move the pawn onto the projected promotion piece."
            if reason is None
            else f"{reason} Move the pawn onto one projected piece."
        )
        self._piece_status.setText(message)
        self._projector_status.setText(message)

    def _show_promotion_confirmation(
        self,
        reason: str | None = None,
    ) -> None:
        telemetry = getattr(self, "_live_gameplay_telemetry", None)
        if telemetry is not None:
            telemetry.pause(monotonic())
        selection = self._pending_promotion_selection
        if selection is None or selection.piece is None:
            return
        if not self._open_projector():
            self._fail_promotion_selection(
                "Promotion confirmation requires a calibrated projector."
            )
            return
        destination = self._physical_board_square(*selection.move[1])
        try:
            self._projector_window.show_promotion_confirmation(
                selection.edge,
                selection.piece,
                destination,
            )
        except (RuntimeError, ValueError) as error:
            self._fail_promotion_selection(
                f"Promotion confirmation cannot be projected: {error}"
            )
            return
        selection.stage = "confirmation"
        self._promotion_activity_detector.reset()
        self._alignment_monitor.set_paused("promotion replacement")
        piece_name = {
            "q": "queen",
            "r": "rook",
            "b": "bishop",
            "n": "knight",
        }[selection.piece]
        instruction = (
            f"{piece_name.capitalize()} selected. Move the pawn to another "
            "option or place that replacement piece on the promotion square. "
            f"To confirm manually, click {square_name(selection.move[1])} on the UI board."
        )
        message = (
            instruction
            if reason is None
            else f"{reason} {instruction}"
        )
        self._piece_status.setText(message)
        self._projector_status.setText(message)

    def _finish_manual_promotion(self, selection: _PendingPromotionSelection) -> None:
        calibration = self._calibration_result
        frame = self._latest_frame
        piece = selection.piece
        controller = self._lichess_game_controller
        if calibration is None or frame is None or piece is None:
            self._fail_promotion_selection("Promotion confirmation lost its calibrated view or selected piece.")
            return
        if controller is None and (
            self._game_mode != "offline-game" or CameraWindow._offline_clock_has_expired(self)
        ):
            self._fail_promotion_selection("The Offline game is no longer available for this promotion.")
            return
        fen = self._legal_game.fen if controller is None else controller.server_fen
        if controller is not selection.manual_controller or fen != selection.manual_fen:
            self._fail_promotion_selection("The game position changed before the promotion could be confirmed.")
            return
        move = selection.move
        try:
            if controller is not None:
                uci, result = controller.prepare_local_move(move, piece)
            self._reference_move_tracker.stage_accepted_reference(
                frame, calibration.mapping.camera_grid, self._board_quarter_turns, move,
            )
        except (ValueError, cv2.error) as error:
            self._fail_promotion_selection(f"Manual promotion could not be completed: {error}")
            return
        telemetry = getattr(self, "_live_gameplay_telemetry", None)
        if telemetry is not None:
            telemetry.discard()
        if controller is None:
            self._accept_offline_promotion(move, piece)
        elif self._begin_lichess_local_move_submission(move, uci, result):
            self._pending_promotion_selection = None
        else:
            self._show_promotion_confirmation("The Lichess connection is not ready.")

    def _verify_promotion_replacement(self) -> None:
        selection = self._pending_promotion_selection
        controller = self._lichess_game_controller
        if (
            selection is None
            or selection.piece is None
            or self._latest_frame is None
            or self._calibration_result is None
        ):
            self._fail_promotion_selection(
                "Promotion replacement lost its active game state."
            )
            return
        if controller is None and self._game_mode != "offline-game":
            self._fail_promotion_selection(
                "Promotion replacement lost its active game state."
            )
            return
        tracking_position = (
            controller.physical_position
            if controller is not None
            else self._piece_synchronizer.position
        )
        source, destination = selection.move
        moving_piece = tracking_position.get(source)
        if moving_piece is None:
            self._fail_promotion_selection(
                "Promotion replacement lost its accepted source piece."
            )
            return
        if self._obstruction_blocks():
            self._occupancy_detector.reset_observations()
            self._reference_move_tracker.reset_activity()
            selection.blackout_frame = self._latest_frame
            self._occupancy_status.setText("Waiting for a clear view of the promotion square.")
            return
        if self._latest_frame is selection.blackout_frame:
            return
        selection.blackout_frame = self._latest_frame
        grid = self._calibration_result.mapping.camera_grid
        observed_at = (
            monotonic()
            if getattr(self, "_live_gameplay_telemetry", None) is not None else 0.0
        )
        try:
            occupancy = self._occupancy_detector.observe(
                self._latest_frame, grid, self._board_quarter_turns,
            )
        except (ValueError, RuntimeError, cv2.error) as error:
            self._fail_promotion_selection(
                f"Promotion occupancy verification failed: {error}"
            )
            return
        if self._detect_automatic_starting_position(occupancy):
            return
        telemetry = CameraWindow._live_gameplay_frame(self, observed_at)
        if telemetry is not None:
            telemetry.occupancy_prediction(self._occupancy_detector.latest_uncertain_predictions)
        if occupancy.state != "stable" or occupancy.result is None:
            self._occupancy_status.setText(
                "Waiting for stable promotion replacement occupancy."
            )
            return
        prediction = self._occupancy_detector.latest
        if prediction is None:
            self._fail_promotion_selection(
                "Promotion occupancy verification returned no current prediction."
            )
            return
        model = self._occupancy_detector.model
        threshold = model.occupancy_threshold
        uncertainty = model.occupancy_uncertainty
        white_probability = float(prediction.white[destination])
        moving_colour_probability = (
            white_probability if moving_piece.isupper() else 1.0 - white_probability
        )
        if telemetry is not None:
            telemetry.verification(
                occupancy_used=True, colour_digest=model.model_digest,
                uncertain_colour=int(
                    1.0 - model.colour_confidence_threshold < white_probability
                    < model.colour_confidence_threshold
                ),
            )
        if not (
            occupancy.result.labels[source] == "empty"
            and occupancy.result.labels[destination] == "occupied"
            and prediction.occupancy[source] <= threshold - uncertainty
            and prediction.occupancy[destination] >= threshold + uncertainty
            and moving_colour_probability >= model.colour_confidence_threshold
        ):
            self._show_promotion_confirmation(
                f"Clear {square_name(source)} and place the selected piece "
                f"on {square_name(destination)}."
            )
            return
        try:
            prepared = (
                None if controller is None
                else controller.prepare_local_move(selection.move, selection.piece)
            )
            self._reference_move_tracker.stage_accepted_reference(
                self._latest_frame,
                grid,
                self._board_quarter_turns,
                selection.move,
            )
        except (ValueError, cv2.error) as error:
            self._fail_promotion_selection(
                f"Promotion replacement verification failed: {error}"
            )
            return
        if prepared is None:
            self._accept_offline_promotion(selection.move, selection.piece)
            return
        uci, result = prepared
        self._pending_promotion_selection = None
        CameraWindow._submit_live_tracked_lichess_move(
            self, telemetry, "capture-promotion" if "x" in result.san else "promotion",
            selection.move, uci, result,
        )

    def _offline_board_action_blocked(self) -> bool:
        return (
            self._game_mode != "offline-game"
            or self._lichess_game_controller is not None
            or self._exclusive_board_diagnostic_active
            or self._reset_to_start_requested
            or self._activate_offline_after_reset
            or self._offline_restore_requested
            or self._pending_promotion_selection is not None
            or self._reconciliation_requested
            or self._reconciliation_blackout_pending
            or self._offline_turn_inference_pending
        )

    def _offline_board_move_error(self) -> str | None:
        if (
            CameraWindow._offline_board_action_blocked(self)
            or getattr(self, "_illegal_board_change_needs_confirmation", False)
        ):
            return "Finish setting up or restoring the Offline game before playing on the UI board."
        if CameraWindow._offline_clock_has_expired(self):
            return "The Offline clock has expired."
        if self._legal_game.status.is_game_over:
            return "The Offline game is over."
        return None

    def _clear_offline_board_selection(self) -> None:
        if getattr(self, "_offline_board_selection", None) is None:
            return
        self._offline_board_selection = None
        self._board_widget.set_selected_square(None)

    def _select_offline_board_square(self, square: Square) -> None:
        error = CameraWindow._offline_board_move_error(self)
        if error is not None:
            CameraWindow._clear_offline_board_selection(self)
            self._piece_status.setText(error)
            return
        selection = self._offline_board_selection
        if selection is not None and selection.fen != self._legal_game.fen:
            CameraWindow._clear_offline_board_selection(self)
            selection = None
        signatures = self._legal_game.legal_move_signatures
        if selection is not None and square == selection.source:
            CameraWindow._clear_offline_board_selection(self)
            self._piece_status.setText("Piece deselected.")
            return
        if any(signature.source == square for signature in signatures):
            self._offline_board_selection = _OfflineBoardSelection(self._legal_game.fen, square)
            self._board_widget.set_selected_square(square)
            self._piece_status.setText(f"Selected {square_name(square)}; click a legal destination.")
            return
        if selection is None:
            self._piece_status.setText(f"No legal move starts from {square_name(square)}.")
            return
        candidates = [
            signature for signature in signatures
            if signature.source == selection.source and signature.destination == square
        ]
        if not candidates:
            self._piece_status.setText(
                f"{square_name(selection.source)}-{square_name(square)} is not legal. Choose another destination."
            )
            return
        candidate = candidates[0]
        if candidate.promotion is not None:
            piece: PromotionPiece = "q"
            if self._promotion_mode == "select-promoted-piece":
                choices: dict[str, PromotionPiece] = {"Queen": "q", "Rook": "r", "Bishop": "b", "Knight": "n"}
                choice, accepted = QInputDialog.getItem(
                    self, "Offline promotion", "Promote to:", list(choices), 0, False,
                )
                if not accepted or self._offline_board_selection is not selection:
                    return
                error = CameraWindow._offline_board_move_error(self)
                if error is not None:
                    self._piece_status.setText(error)
                    return
                piece = choices[choice]
            candidate = next(signature for signature in candidates if signature.promotion == piece)
        move = candidate.source, candidate.destination
        previous_position = self._legal_game.position
        try:
            accepted = self._legal_game.apply_move(*move, candidate.promotion)
        except ValueError as error:
            self._piece_status.setText(f"Offline move could not be played: {error}")
            return
        CameraWindow._pause_offline_camera_tracking(self, "UI move paused physical tracking.")
        CameraWindow._finish_offline_move(
            self, move, previous_position, accepted, camera_confirmed=False,
        )

    def _pause_offline_camera_tracking(self, reason: str) -> None:
        if not self._offline_camera_paused:
            vision_discontinuity(self, reason)
        self._offline_camera_paused = True
        self._offline_resync_last_frame = self._latest_frame
        self._offline_resync_confirmation = None
        self._startup_offline_reference_refresh_pending = False
        self._reference_move_tracker.clear()
        self._occupancy_detector.reset_observations()
        self._gameplay_confirmation_occupied_ui = None
        if self._illegal_correction_projection_active or self._offline_move_marking_active:
            self._black_projector()
        self._board_widget.set_reconciliation_squares(())
        self._occupancy_status.setText(_OFFLINE_CAMERA_PAUSED_MESSAGE)

    def _can_undo_offline_move(self) -> bool:
        return (
            self._game_mode == "offline-game"
            and self._lichess_game_controller is None
            and self._legal_game is self._offline_undo_game
            and bool(self._offline_undo_clocks)
            and self._legal_game.can_rollback
        )

    def _undo_last_offline_move(self) -> None:
        if not CameraWindow._can_undo_offline_move(self):
            self._piece_status.setText("No Offline move can be undone in this session.")
            return
        if CameraWindow._offline_board_action_blocked(self) or self._calibrator.active:
            self._piece_status.setText("Finish the current board operation before undoing a move.")
            return
        restored = self._legal_game.rollback()
        clock = self._offline_undo_clocks.pop()
        turn = restored.status.turn
        self._offline_clock.restore(
            clock.white_time_ms, clock.black_time_ms, turn,
            has_started=clock.has_started,
        )
        if self._offline_clock_enabled:
            self._offline_clock.start(turn)
        CameraWindow._clear_offline_board_selection(self)
        CameraWindow._pause_offline_camera_tracking(self, "Undo paused physical tracking.")
        if getattr(self, "_illegal_board_change_squares", ()):
            self._board_widget.set_reconciliation_squares(())
        CameraWindow._clear_rejected_move(self)
        self._illegal_correction_last_projected_move = None
        self._board_widget.set_illegal_source(None)
        self._board_widget.set_guidance_move(None)
        self._board_widget.set_last_move(None)
        self._board_widget.set_pieces(restored.position)
        self._board_widget.set_occupied_squares(restored.position)
        self._persist_game_state()
        self._update_turn_indicator()
        self._refresh_offline_clock_display()
        self._piece_status.setText(
            f"Undid {restored.san}; {turn} to move. "
            "Match the physical board to the displayed position."
        )

    def _accept_offline_promotion(
        self,
        move: tuple[tuple[int, int], tuple[int, int]],
        piece: PromotionPiece,
    ) -> None:
        previous_position = self._piece_synchronizer.position
        game_advanced = False
        try:
            legal_move = self._legal_game.apply_move(
                move[0],
                move[1],
                piece,
            )
            game_advanced = True
            self._piece_synchronizer.accept_authoritative_move(
                move[0], move[1], legal_move.position,
            )
            self._reference_move_tracker.commit_accepted(move)
        except ValueError as error:
            self._piece_synchronizer.restore(previous_position)
            if game_advanced:
                self._legal_game.rollback()
            self._reference_move_tracker.reset_activity()
            self._fail_promotion_selection(
                f"Promotion replacement was rejected: {error}"
            )
            return
        self._pending_promotion_selection = None
        telemetry = getattr(self, "_live_gameplay_telemetry", None)
        if telemetry is not None:
            move_kind = "capture-promotion" if "x" in legal_move.san else "promotion"
            telemetry.accept(
                move_kind, at=monotonic(), uci=legal_move.uci, san=legal_move.san,
            )
        else:
            move_kind = "capture-promotion" if "x" in legal_move.san else "promotion"
        CameraWindow._finish_offline_move(self, move, previous_position, legal_move)

    def _finish_offline_move(
        self, move: tuple[Square, Square], previous_position: Position, legal_move: LegalMoveResult,
        *, camera_confirmed: bool = True,
    ) -> None:
        CameraWindow._clear_offline_board_selection(self)
        if getattr(self, "_offline_turn_inference_pending", False):
            self._offline_turn_inference_pending = False
            self._pending_offline_games = None
        self._board_widget.set_pieces(legal_move.position)
        self._board_widget.set_occupied_squares(legal_move.position)
        telemetry = getattr(self, "_live_gameplay_telemetry", None)
        if telemetry is not None:
            telemetry.mark_ui_updated(at=monotonic())
        self._board_widget.set_illegal_source(None)
        self._board_widget.set_guidance_move(None)
        self._board_widget.set_last_move(move)
        if getattr(self, "_illegal_board_change_squares", ()):
            self._board_widget.set_reconciliation_squares(())
        CameraWindow._clear_rejected_move(self)
        if camera_confirmed:
            self._persist_piece_position(legal_move.position)
            self._persist_move_reference()
            vision_move_accepted(
                self,
                previous_position,
                legal_move.position,
                finished=legal_move.status.is_game_over,
            )
        offline_clock_move_accepted = getattr(
            self, "_offline_clock_move_accepted", None
        )
        if offline_clock_move_accepted is not None:
            offline_clock_move_accepted()
        self._persist_game_state()
        self._update_turn_indicator()
        self._piece_status.setText(
            f"Legal move {legal_move.san} accepted; "
            f"{legal_move.status.turn} to move."
        )
        if camera_confirmed:
            self._project_offline_accepted_move(move)

    def _fail_promotion_selection(self, message: str) -> None:
        telemetry = getattr(self, "_live_gameplay_telemetry", None)
        if telemetry is not None:
            telemetry.discard()
        self._pending_promotion_selection = None
        self._promotion_activity_detector.reset()
        self._projector_window.show_black()
        self._alignment_monitor.set_black()
        controller = self._lichess_game_controller
        if controller is not None:
            synchronization = controller.require_reconciliation(message)
            self._lichess_sync_status.setText(synchronization.message)
            self._piece_status.setText(synchronization.message)
        else:
            self._piece_status.setText(message)
        self._projector_status.setText(message)

    def _submit_live_tracked_lichess_move(
        self, telemetry: LiveGameplayTelemetry | None, move_kind: str,
        move: tuple[Square, Square], uci: str, result: LegalMoveResult,
        *, compound_candidate: CompoundMoveCandidate | None = None,
    ) -> None:
        accepted_at = None if telemetry is None else monotonic()
        if compound_candidate is None:
            submitted = self._begin_lichess_local_move_submission(move, uci, result)
        else:
            submitted = self._begin_lichess_local_move_submission(
                move, uci, result, compound_candidate=compound_candidate,
            )
        if telemetry is not None and accepted_at is not None:
            if submitted:
                self._pending_lichess_telemetry_move_kind = move_kind
                self._pending_lichess_telemetry_accepted_at = accepted_at
            else:
                telemetry.discard()

    def _begin_lichess_local_move_submission(
        self,
        move: tuple[tuple[int, int], tuple[int, int]],
        uci: str,
        legal_move: LegalMoveResult,
        *,
        compound_candidate: CompoundMoveCandidate | None = None,
    ) -> bool:
        controller = self._lichess_game_controller
        client = self._lichess_client
        if (
            controller is None
            or client is None
            or self._lichess_submission_thread is not None
        ):
            self._reference_move_tracker.reset_activity()
            self._piece_status.setText(
                "Cannot submit the physical move because the Lichess "
                "connection is not ready."
            )
            return False
        thread = QThread(self)
        worker = LichessMoveSubmissionWorker(
            client,
            controller.game_id,
            uci,
            controller.server_moves,
            confirmed_fen=controller.server_fen,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.accepted.connect(self._lichess_local_move_accepted)
        worker.rejected.connect(self._lichess_local_move_rejected)
        worker.uncertain.connect(self._lichess_local_move_uncertain)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._lichess_submission_finished)
        thread.finished.connect(thread.deleteLater)
        self._pending_lichess_local_move = move
        self._pending_lichess_local_uci = uci
        self._pending_lichess_local_result = legal_move
        self._pending_lichess_compound_candidate = compound_candidate
        self._lichess_submission_thread = thread
        self._lichess_submission_worker = worker
        message = (
            f"Submitting physical move {square_name(move[0])}-"
            f"{square_name(move[1])} to Lichess."
        )
        self._piece_status.setText(message)
        self._lichess_sync_status.setText(message)
        self._record_runtime_diagnostic(
            "lichess-local-move-submitting",
            message,
            details={"uci": uci, "game_id": controller.game_id},
            include_images=True,
        )
        vision_submission(
            self,
            self._piece_synchronizer.position,
            legal_move.position,
        )
        thread.start()
        return True

    def _lichess_local_move_accepted(
        self,
        game_id: str,
        uci: str,
    ) -> None:
        controller = self._lichess_game_controller
        move = self._pending_lichess_local_move
        legal_move = self._pending_lichess_local_result
        compound_candidate = getattr(
            self,
            "_pending_lichess_compound_candidate",
            None,
        )
        if (
            controller is None
            or move is None
            or legal_move is None
            or game_id != controller.game_id
            or uci != self._pending_lichess_local_uci
        ):
            return
        previous_position = self._piece_synchronizer.position
        try:
            position_update = (
                self._piece_synchronizer.accept_authoritative_move(
                    move[0],
                    move[1],
                    legal_move.position,
                )
            )
            promotion: PromotionPiece | None = (
                cast(PromotionPiece, uci[4])
                if len(uci) == 5
                else None
            )
            committed = (
                controller.commit_local_move(move, promotion)
                if compound_candidate is None
                else controller.commit_compound_reply(move, promotion)
            )
            self._reference_move_tracker.commit_accepted(move)
        except ValueError as error:
            self._piece_synchronizer.restore(previous_position)
            self._reference_move_tracker.reset_activity()
            telemetry = getattr(self, "_live_gameplay_telemetry", None)
            if telemetry is not None:
                telemetry.discard(
                    reason="lichess-local-commit-failed",
                    message=str(error),
                )
            synchronization = controller.require_reconciliation(
                f"Lichess accepted {uci}, but the local commit failed: "
                f"{error}"
            )
            self._piece_status.setText(synchronization.message)
            self._lichess_sync_status.setText(synchronization.message)
            self._clear_pending_lichess_local_move()
            return
        if self._lichess_worker is not None:
            self._lichess_worker.note_local_move(
                game_id,
                uci,
                controller.server_fen,
            )
        telemetry = getattr(self, "_live_gameplay_telemetry", None)
        telemetry_move_kind = getattr(
            self,
            "_pending_lichess_telemetry_move_kind",
            None,
        )
        telemetry_accepted_at = getattr(
            self,
            "_pending_lichess_telemetry_accepted_at",
            None,
        )
        if (
            telemetry is not None
            and telemetry_move_kind is not None
            and telemetry_accepted_at is not None
        ):
            telemetry.accept(
                telemetry_move_kind,
                at=telemetry_accepted_at,
                uci=legal_move.uci,
                san=legal_move.san,
            )
        self._board_widget.set_pieces(position_update.position)
        self._board_widget.set_occupied_squares(position_update.position)
        if telemetry is not None:
            telemetry.mark_ui_updated(at=monotonic())
        self._board_widget.set_illegal_source(None)
        self._board_widget.set_last_move(move)
        CameraWindow._clear_rejected_move(self)
        self._persist_piece_position(position_update.position)
        self._persist_move_reference()
        vision_move_accepted(
            self,
            previous_position,
            position_update.position,
            submission=True,
            finished=committed.status.is_game_over,
        )
        if self._latest_lichess_state is not None:
            remote_status = "started"
            winner: PlayerColor | None = None
            if committed.status.is_game_over:
                if committed.status.is_checkmate:
                    remote_status = "mate"
                    winner = (
                        "black"
                        if committed.status.turn == "white"
                        else "white"
                    )
                elif committed.status.is_stalemate:
                    remote_status = "stalemate"
                else:
                    remote_status = "draw"
            self._update_lichess_board(
                replace(
                    self._latest_lichess_state,
                    moves=controller.server_moves,
                    fen=controller.server_fen,
                    turn=committed.status.turn,
                    status=remote_status,
                    winner=winner,
                    result=committed.status.result,
                )
            )
            if (
                committed.status.is_game_over
                and self._latest_lichess_game is not None
            ):
                self._update_lichess_game_information(
                    self._latest_lichess_game,
                    clocks_available=self._lichess_clocks_available,
                )
        message = (
            f"Lichess accepted {square_name(move[0])}-"
            f"{square_name(move[1])}; {committed.status.turn} to move."
            if compound_candidate is None
            else (
                "Lichess accepted "
                f"{compound_candidate.opponent_signature.uci} then "
                f"{square_name(move[0])}-{square_name(move[1])}; "
                f"{committed.status.turn} to move."
            )
        )
        self._piece_status.setText(message)
        self._lichess_sync_status.setText(message)
        self._record_runtime_diagnostic(
            "lichess-local-move-accepted",
            message,
            details={
                "uci": uci,
                "game_id": game_id,
                "compound_opponent_uci": (
                    None
                    if compound_candidate is None
                    else compound_candidate.opponent_signature.uci
                ),
            },
            include_images=True,
        )
        self._clear_pending_lichess_local_move()
        self._project_accepted_move(move)

    def _lichess_local_move_rejected(
        self,
        game_id: str,
        uci: str,
        reason: str,
    ) -> None:
        controller = self._lichess_game_controller
        move = self._pending_lichess_local_move
        if (
            controller is None
            or move is None
            or game_id != controller.game_id
            or uci != self._pending_lichess_local_uci
        ):
            return
        self._reference_move_tracker.reset_activity()
        self._last_rejected_move = move
        self._illegal_move_clock_player = None
        self._board_widget.set_illegal_source(move[0])
        message = (
            f"Lichess did not accept {square_name(move[0])}-"
            f"{square_name(move[1])}: {reason} Restore the physical move."
        )
        self._piece_status.setText(message)
        self._lichess_sync_status.setText(message)
        self._record_runtime_diagnostic(
            "lichess-local-move-rejected",
            message,
            details={"uci": uci, "game_id": game_id},
            include_images=True,
        )
        telemetry = getattr(self, "_live_gameplay_telemetry", None)
        if telemetry is not None:
            telemetry.discard(
                reason="lichess-submission-rejected",
                message=reason,
            )
        self._clear_pending_lichess_local_move()
        self._project_illegal_move_correction(move)

    def _lichess_local_move_uncertain(
        self,
        game_id: str,
        uci: str,
        reason: str,
    ) -> None:
        controller = self._lichess_game_controller
        move = self._pending_lichess_local_move
        if (
            controller is None
            or move is None
            or game_id != controller.game_id
            or uci != self._pending_lichess_local_uci
        ):
            return
        self._reference_move_tracker.reset_activity()
        synchronization = controller.require_reconciliation(
            f"The outcome of Lichess move {uci} is uncertain. {reason}"
        )
        self._last_rejected_move = move
        self._illegal_move_clock_player = None
        self._board_widget.set_illegal_source(move[0])
        self._piece_status.setText(synchronization.message)
        self._lichess_sync_status.setText(synchronization.message)
        self._record_runtime_diagnostic(
            "lichess-local-move-uncertain",
            synchronization.message,
            details={"uci": uci, "game_id": game_id},
            include_images=True,
        )
        telemetry = getattr(self, "_live_gameplay_telemetry", None)
        if telemetry is not None:
            telemetry.discard(
                reason="lichess-submission-uncertain",
                message=reason,
            )
        self._clear_pending_lichess_local_move()
        self._project_illegal_move_correction(move)

    def _clear_pending_lichess_local_move(self) -> None:
        self._pending_lichess_local_move = None
        self._pending_lichess_local_uci = None
        self._pending_lichess_local_result = None
        self._pending_lichess_compound_candidate = None
        self._pending_lichess_telemetry_move_kind = None
        self._pending_lichess_telemetry_accepted_at = None

    def _reset_pieces_to_start(self) -> None:
        if self._latest_frame is None or self._calibration_result is None:
            self._piece_status.setText(
                "Cannot reset pieces until the camera board is calibrated."
            )
            return
        self._black_projector()
        self._reset_to_start_requested = True
        self._piece_side_orientation_needs_detection = True
        self._occupancy_detector.reset()
        self._latest_stable_occupied_ui = None
        self._piece_status.setText(
            "Checking the physical board before resetting pieces."
        )
        self._occupancy_status.setText(
            "Reset verification: detecting the starting position."
        )

    def _complete_starting_position_reset(
        self,
        occupied: frozenset[tuple[int, int]],
    ) -> None:
        vision_discontinuity(self, "Starting-position reset.")
        self._reset_to_start_requested = False
        if occupied != starting_occupied_squares():
            self._piece_status.setText(
                "Cannot reset pieces: the physical board is not in the "
                "standard starting position."
            )
            self._occupancy_status.setText(
                "Reset verification finished without changing the "
                "logical position."
            )
            if self._automatic_start_reset_recovery:
                self._automatic_start_reset_recovery = False
                self._activate_offline_after_reset = False
                self._offline_mode_recovery_error = (
                    "The saved Offline game is still pending because the "
                    "physical board is not in the standard starting "
                    "position. Select Offline mode to choose a recovery "
                    "action."
                )
                self._piece_status.setText(
                    self._offline_mode_recovery_error
                )
            elif self._activate_offline_after_reset:
                self._reset_to_start_requested = True
                self._piece_status.setText(
                    "Arrange all pieces in the standard starting position "
                    "to begin an Offline legal game."
                )
            return
        self._lichess_resync_game_id = None
        self._lichess_resync_last_frame = None
        self._startup_offline_reference_refresh_pending = False
        self._offline_restore_requested = False
        self._offline_camera_paused = False
        self._offline_resync_last_frame = None
        self._offline_resync_confirmation = None
        CameraWindow._clear_offline_board_selection(self)
        if self._reconciliation_requested:
            self._reconciliation_requested = False
            self._reconciliation_blackout_pending = False
            self._reconciliation_reference_acceptance_pending = False
            self._reconciliation_blackout_generation += 1
            self._reconcile_button.setText("Reconcile physical board")
        self._board_widget.set_reconciliation_squares(())
        self._piece_synchronizer.reset()
        self._legal_game.reset()
        CameraWindow._refresh_approved_board_model(self)
        CameraWindow._refresh_approved_obstruction_model(self)
        telemetry = getattr(self, "_live_gameplay_telemetry", None)
        if telemetry is not None:
            telemetry.reset_offline_game()
        undo_clocks = getattr(self, "_offline_undo_clocks", None)
        if undo_clocks is not None:
            undo_clocks.clear()
        offline_clock = getattr(self, "_offline_clock", None)
        if offline_clock is not None:
            offline_clock.reset(self._legal_game.status.turn)
        self._offline_turn_inference_pending = False
        self._pending_offline_games = None
        if self._activate_offline_after_reset:
            self._automatic_start_reset_recovery = False
            self._activate_offline_after_reset = False
            self._pending_offline_restore_game = None
            self._offline_mode_recovery_error = None
            self._game_mode = "offline-game"
            self._game_mode_selector.blockSignals(True)
            self._game_mode_selector.setCurrentIndex(1)
            self._game_mode_selector.blockSignals(False)
            self._sync_game_mode_actions()
        self._update_turn_indicator()
        update = self._piece_synchronizer.observe(
            occupied,
        )
        self._board_widget.set_pieces(update.position)
        self._board_widget.set_occupied_squares(occupied)
        self._latest_stable_occupied_ui = occupied
        self._gameplay_confirmation_occupied_ui = None
        self._persist_piece_position(update.position)
        self._persist_game_state()
        self._board_widget.set_illegal_source(None)
        CameraWindow._clear_rejected_move(self)
        self._illegal_correction_last_projected_move = None
        self._board_widget.set_last_move(None)
        self._piece_status.setText(update.message)
        if self._latest_frame is None or self._calibration_result is None:
            raise RuntimeError(
                "Reset verification completed without a calibrated frame."
            )
        self._reference_move_tracker.set_reference(
            self._latest_frame,
            self._calibration_result.mapping.camera_grid,
            self._board_quarter_turns,
        )
        self._persist_move_reference()
        self._occupancy_status.setText(
            "Starting position confirmed; move reference replaced."
        )

    def _project_accepted_move(
        self,
        move: tuple[tuple[int, int], tuple[int, int]],
    ) -> None:
        telemetry = getattr(self, "_live_gameplay_telemetry", None)
        if telemetry is not None:
            telemetry.mark_projector_requested(at=monotonic())
        if (
            self._board_orientation_needs_detection
            or self._piece_side_orientation_needs_detection
        ):
            self._projector_status.setText(
                "Move accepted; physical projection is waiting for "
                "White-side orientation."
            )
            return
        if self._calibration_result is None or not self._open_projector():
            self._projector_status.setText(
                "Move accepted, but no calibrated projector is available."
            )
            return
        source, destination = move
        try:
            physical_source = self._physical_board_square(*source)
            physical_destination = self._physical_board_square(*destination)
            self._projector_window.show_move(
                physical_source,
                physical_destination,
                source_is_light=(sum(source) % 2 == 0),
                destination_is_light=(sum(destination) % 2 == 0),
            )
        except (RuntimeError, ValueError) as error:
            self._projector_status.setText(
                f"Move accepted, but projection failed: {error}"
            )
            return
        self._alignment_monitor.set_paused("accepted move indication")
        source_name = f"{chr(ord('a') + source[1])}{8 - source[0]}"
        destination_name = (
            f"{chr(ord('a') + destination[1])}{8 - destination[0]}"
        )
        self._projector_status.setText(
            f"Projecting move {source_name}-{destination_name} for 2 seconds."
        )
        QTimer.singleShot(2000, self._finish_move_projection)

    def _project_offline_accepted_move(
        self,
        move: tuple[tuple[int, int], tuple[int, int]],
    ) -> None:
        telemetry = getattr(self, "_live_gameplay_telemetry", None)
        if telemetry is not None:
            telemetry.mark_projector_requested(at=monotonic())
        if (
            self._board_orientation_needs_detection
            or self._piece_side_orientation_needs_detection
        ):
            self._projector_status.setText(
                "Accepted Offline move; physical marking is waiting for "
                "White-side orientation."
            )
            return
        if self._calibration_result is None or not self._open_projector():
            return
        source, destination = move
        try:
            self._projector_window.show_move(
                self._physical_board_square(*source),
                self._physical_board_square(*destination),
                source_is_light=(sum(source) % 2 == 0),
                destination_is_light=(sum(destination) % 2 == 0),
            )
        except (RuntimeError, ValueError) as error:
            self._projector_status.setText(
                f"Accepted-move projection failed: {error}"
            )
            return
        self._offline_move_marking_generation += 1
        generation = self._offline_move_marking_generation
        self._offline_move_marking_active = True
        self._offline_move_marking_blackout_pending = False
        self._alignment_monitor.set_paused("Offline accepted move marking")
        self._projector_status.setText(
            "Showing the accepted Offline move for 0.5 seconds."
        )
        QTimer.singleShot(
            500,
            lambda: self._finish_offline_move_marking(generation),
        )

    def _finish_offline_move_marking(self, generation: int) -> None:
        if (
            generation != self._offline_move_marking_generation
            or not self._offline_move_marking_active
        ):
            return
        self._offline_move_marking_active = False
        self._offline_move_marking_blackout_pending = True
        self._projector_window.show_black()
        self._alignment_monitor.set_black()
        self._offline_blackout_settling_detector.reset()
        self._reference_move_tracker.reset_activity()
        self._projector_status.setText(
            "Accepted-move marking removed; projector black is settling."
        )
        QTimer.singleShot(
            1000,
            lambda: self._finish_offline_move_marking_blackout(generation),
        )

    def _observe_offline_move_marking_blackout(self) -> None:
        if (
            self._latest_frame is None
            or self._calibration_result is None
            or not self._offline_move_marking_blackout_pending
        ):
            return
        try:
            update = self._offline_blackout_settling_detector.observe(
                self._latest_frame,
                self._calibration_result.mapping.camera_grid,
            )
        except (ValueError, RuntimeError, cv2.error) as error:
            self._occupancy_status.setText(
                "Adaptive projector-black settling unavailable; waiting for "
                f"the one-second fallback: {error}"
            )
            return
        if update.state in ("stable", "timeout"):
            self._finish_offline_move_marking_blackout(
                self._offline_move_marking_generation,
                update.state,
            )
            return
        self._occupancy_status.setText(
            "Accepted-move marking removed; waiting for projector black to "
            f"settle ({update.stable_observations}/"
            f"{update.required_observations} stable observations after "
            "400 ms)."
        )

    def _finish_offline_move_marking_blackout(
        self,
        generation: int,
        reason: Literal["stable", "timeout", "fallback"] = "fallback",
    ) -> None:
        if (
            generation != self._offline_move_marking_generation
            or self._offline_move_marking_active
            or not self._offline_move_marking_blackout_pending
        ):
            return
        self._offline_move_marking_blackout_pending = False
        if (
            reason == "stable"
            and self._latest_frame is not None
            and self._calibration_result is not None
        ):
            try:
                self._reference_move_tracker.set_reference(
                    self._latest_frame,
                    self._calibration_result.mapping.camera_grid,
                    self._board_quarter_turns,
                )
                self._persist_move_reference()
            except (ValueError, cv2.error) as error:
                self._occupancy_status.setText(
                    "Projector black settled, but the accepted visual "
                    f"reference could not be refreshed: {error}"
                )
        self._reference_move_tracker.reset_activity()
        self._projector_status.setText(
            "Projector black confirmed by the camera; watching for the next "
            "Offline move."
            if reason == "stable"
            else "Projector black reached the one-second fallback; watching "
            "for the next Offline move."
        )

    def _update_lichess_synchronization_projection(self) -> None:
        controller = self._lichess_game_controller
        if controller is None:
            return
        signature = controller.expected_signature
        if signature is None:
            self._last_projected_lichess_uci = None
            self._board_widget.set_guidance_move(None)
            self._cancel_lichess_guidance_activity()
            return
        projected = self._project_lichess_move_guidance(
            (signature.source, signature.destination),
            ()
            if signature.kind == "castling"
            else tuple(
                change.square
                for change in signature.changes
                if change.square
                not in (signature.source, signature.destination)
            ),
        )
        self._last_projected_lichess_uci = (
            signature.uci if projected else None
        )

    def _refresh_pending_lichess_guidance(self) -> None:
        controller = self._lichess_game_controller
        if controller is None or controller.expected_signature is None:
            return
        self._last_projected_lichess_uci = None
        self._update_lichess_synchronization_projection()

    def _project_lichess_move_guidance(
        self,
        move: tuple[tuple[int, int], tuple[int, int]],
        additional_squares: tuple[tuple[int, int], ...] = (),
    ) -> bool:
        source, destination = move
        guidance_squares = tuple(
            dict.fromkeys((source, destination, *additional_squares))
        )
        move_name = f"{square_name(source)}-{square_name(destination)}"
        self._board_widget.set_illegal_source(None)
        self._board_widget.set_reconciliation_squares(())
        if additional_squares:
            self._board_widget.set_guidance_squares(guidance_squares)
        else:
            self._board_widget.set_guidance_move(move)
        if (
            self._board_orientation_needs_detection
            or self._piece_side_orientation_needs_detection
        ):
            self._cancel_lichess_guidance_activity()
            self._projector_window.show_black()
            self._alignment_monitor.set_black()
            self._projector_status.setText(
                f"Lichess move {move_name} is pending until White-side "
                "orientation is resolved."
            )
            return False
        if self._calibration_result is None or not self._open_projector():
            self._projector_status.setText(
                f"Lichess move {move_name} is pending, but no calibrated "
                "projector is available."
            )
            return False
        try:
            if additional_squares:
                self._projector_window.show_move_squares(
                    tuple(
                        (
                            *self._physical_board_square(*square),
                            sum(square) % 2 == 0,
                        )
                        for square in guidance_squares
                    )
                )
            else:
                self._projector_window.show_move(
                    self._physical_board_square(*source),
                    self._physical_board_square(*destination),
                    source_is_light=(sum(source) % 2 == 0),
                    destination_is_light=(sum(destination) % 2 == 0),
                )
        except (RuntimeError, ValueError) as error:
            self._projector_status.setText(
                f"Lichess move guidance failed: {error}"
            )
            return False
        self._resume_board_edge_activity_indicator()
        reprojection = self._lichess_guidance_reprojection_pending
        self._alignment_monitor.set_paused("Lichess move guidance")
        self._lichess_guidance_generation += 1
        self._lichess_guidance_projection_active = True
        self._lichess_guidance_blackout_pending = False
        self._lichess_guidance_reprojection_pending = False
        self._lichess_guidance_squares = guidance_squares
        self._lichess_guidance_activity_logged = False
        status_message = (
            f"Projecting pending Lichess move {move_name} until board entry."
        )
        self._projector_status.setText(status_message)
        self._record_runtime_diagnostic(
            (
                "lichess-guidance-reprojected"
                if reprojection
                else "lichess-guidance-projected"
            ),
            status_message,
            details={
                "move": move_name,
                "squares": [
                    square_name(square)
                    for square in guidance_squares
                ],
                "generation": self._lichess_guidance_generation,
            },
            include_images=True,
        )
        return True

    def _observe_lichess_guidance_activity(self) -> None:
        if (
            not self._lichess_guidance_projection_active
            or not self._board_edge_indicator_active
        ):
            return
        status_message = (
            "Hand entered the board; guidance is returning to black before "
            "move verification."
        )
        self._projector_status.setText(status_message)
        if not self._lichess_guidance_activity_logged:
            self._lichess_guidance_activity_logged = True
            self._record_runtime_diagnostic(
                "lichess-guidance-hand-entered",
                status_message,
                details={
                    "generation": self._lichess_guidance_generation,
                },
                include_images=True,
            )
        self._begin_lichess_guidance_observation("boundary-entry")

    def _begin_lichess_guidance_observation(
        self,
        reason: str = "manual",
    ) -> None:
        if not self._lichess_guidance_projection_active:
            return
        generation = self._lichess_guidance_generation
        self._lichess_guidance_projection_active = False
        self._lichess_guidance_blackout_pending = True
        self._lichess_guidance_reprojection_pending = True
        self._suspend_board_edge_activity_indicator()
        self._projector_window.show_black()
        self._alignment_monitor.set_black()
        self._lichess_blackout_settling_detector.reset()
        self._reference_move_tracker.reset_activity()
        status_message = (
            "Projector returned to black and is settling before move "
            f"verification ({reason})."
        )
        self._projector_status.setText(status_message)
        self._record_runtime_diagnostic(
            "lichess-guidance-blackout-started",
            status_message,
            details={
                "generation": generation,
                "reason": reason,
            },
            include_images=True,
        )
        QTimer.singleShot(
            1000,
            lambda: self._finish_lichess_guidance_blackout(
                generation,
                "fallback",
            ),
        )

    def _observe_lichess_guidance_blackout(self) -> None:
        if (
            self._latest_frame is None
            or self._calibration_result is None
            or not self._lichess_guidance_blackout_pending
        ):
            return
        try:
            update = self._lichess_blackout_settling_detector.observe(
                self._latest_frame,
                self._calibration_result.mapping.camera_grid,
            )
        except (ValueError, RuntimeError, cv2.error) as error:
            self._projector_status.setText(
                "Adaptive projector-black settling unavailable; waiting for "
                f"the one-second fallback: {error}"
            )
            return
        if update.state in ("stable", "timeout"):
            self._finish_lichess_guidance_blackout(
                self._lichess_guidance_generation,
                update.state,
            )
            return
        self._occupancy_status.setText(
            "Opponent-move guidance removed; waiting for projector black "
            f"to settle ({update.stable_observations}/"
            f"{update.required_observations} stable observations after "
            "400 ms)."
        )

    def _finish_lichess_guidance_blackout(
        self,
        generation: int,
        reason: Literal["stable", "timeout", "fallback"] = "fallback",
    ) -> None:
        if (
            generation != self._lichess_guidance_generation
            or self._lichess_guidance_projection_active
            or not self._lichess_guidance_blackout_pending
        ):
            return
        self._lichess_guidance_blackout_pending = False
        self._reference_move_tracker.reset_activity()
        CameraWindow._request_starting_position_probe(self)
        status_message = (
            "Projector black exposure stabilized; verifying the pending "
            "physical move."
            if reason == "stable"
            else "Projector blackout reached the one-second fallback; "
            "verifying the pending physical move."
        )
        self._projector_status.setText(status_message)
        self._record_runtime_diagnostic(
            "lichess-guidance-verification-ready",
            status_message,
            details={
                "generation": generation,
                "reason": reason,
            },
            include_images=True,
        )

    def _cancel_lichess_guidance_activity(self) -> None:
        self._lichess_guidance_generation += 1
        self._lichess_guidance_projection_active = False
        self._lichess_guidance_blackout_pending = False
        self._lichess_guidance_reprojection_pending = False
        self._lichess_guidance_squares = ()
        self._lichess_guidance_activity_logged = False
        self._lichess_blackout_settling_detector.reset()
        self._resume_board_edge_activity_indicator()

    def _restore_pending_lichess_guidance_after_no_change(
        self,
        update: ReferenceTrackerUpdate,
    ) -> None:
        controller = self._lichess_game_controller
        if (
            update.state != "watching"
            or not self._lichess_guidance_reprojection_pending
            or controller is None
            or controller.expected_signature is None
        ):
            return
        self._update_lichess_synchronization_projection()
        if self._lichess_guidance_projection_active:
            self._occupancy_status.setText(
                "No physical move detected; pending Lichess guidance "
                "restored."
            )

    @staticmethod
    def _illegal_lichess_move_player(
        controller: LichessGameController,
        move: tuple[tuple[int, int], tuple[int, int]],
    ) -> PlayerColor | None:
        signatures = controller.local_move_signatures
        if signatures and all(
            (signature.source, signature.destination) != move for signature in signatures
        ):
            return controller.physical_turn
        return None

    def _reject_unconfirmed_lichess_move(
        self,
        move: tuple[tuple[int, int], tuple[int, int]],
    ) -> None:
        controller = self._lichess_game_controller
        self._reference_move_tracker.reset_activity()
        self._board_widget.set_guidance_move(None)
        self._last_rejected_move = move
        self._illegal_move_clock_player = (
            CameraWindow._illegal_lichess_move_player(controller, move)
            if controller is not None
            else None
        )
        self._board_widget.set_illegal_source(move[0])
        expected = (
            None if controller is None else controller.expected_signature
        )
        if expected is None:
            message = (
                f"Physical move {square_name(move[0])}-"
                f"{square_name(move[1])} is not yet present in Lichess. "
                "Restore the physical board and make the move in the "
                "Lichess browser first."
            )
        else:
            message = (
                f"Physical move {square_name(move[0])}-"
                f"{square_name(move[1])} does not match pending Lichess move "
                f"{square_name(expected.source)}-"
                f"{square_name(expected.destination)}. Restore the board or "
                "complete the pending move."
            )
        self._piece_status.setText(message)
        self._lichess_sync_status.setText(message)
        self._record_runtime_diagnostic(
            "lichess-physical-move-rejected",
            message,
            include_images=True,
        )
        self._project_illegal_move_correction(move)

    def _project_illegal_move_correction(
        self,
        move: tuple[tuple[int, int], tuple[int, int]],
    ) -> None:
        CameraWindow._project_illegal_correction_squares(
            self,
            tuple(dict.fromkeys(move)),
            vacated_squares=(move[0],),
        )

    def _clear_rejected_move(self) -> None:
        self._last_rejected_move = None
        self._illegal_board_change_squares = ()
        self._illegal_board_change_needs_confirmation = False
        self._illegal_move_clock_player = None

    def _project_illegal_correction_squares(
        self,
        logical_squares: tuple[tuple[int, int], ...],
        *,
        vacated_squares: tuple[tuple[int, int], ...] = (),
    ) -> None:
        vision_move_rejected(self)
        if (
            self._illegal_correction_projection_active
            or self._illegal_correction_blackout_pending
        ):
            return
        if self._calibration_result is None or not self._open_projector():
            self._projector_status.setText(
                "Illegal move marked in red on the UI, but no calibrated "
                "projector is available."
            )
            return
        if not logical_squares:
            raise ValueError("At least one correction square is required.")
        correction_squares = tuple(
            dict.fromkeys(
                self._physical_board_square(*square)
                for square in logical_squares
            )
        )
        labels: tuple[CorrectionLabel, ...] = ()
        if vacated_squares:
            controller = self._lichess_game_controller
            position = (
                self._piece_synchronizer.position if controller is None
                else controller.physical_position
            )
            player = self._illegal_move_clock_player or (
                self._legal_game.status.turn if controller is None else controller.physical_turn
            )
            edge = _physical_rank_edge(7 if player == "white" else 0, self._board_quarter_turns)
            labels = tuple(
                CorrectionLabel(self._physical_board_square(*square), piece.upper(), edge)
                for square in vacated_squares
                if (piece := position.get(square)) is not None
            )
        try:
            if len(correction_squares) == 1:
                self._projector_window.show_illegal_square(
                    *correction_squares[0], labels=labels,
                )
            elif len(correction_squares) == 2:
                self._projector_window.show_correction(
                    correction_squares[0],
                    correction_squares[1],
                    labels=labels,
                )
            else:
                self._projector_window.show_reconciliation(
                    correction_squares, labels=labels,
                )
        except (RuntimeError, ValueError) as error:
            self._projector_status.setText(
                f"Illegal move marked on the UI, but projection failed: "
                f"{error}"
            )
            return
        self._resume_board_edge_activity_indicator()
        self._alignment_monitor.set_paused("illegal move indication")
        self._illegal_correction_generation += 1
        self._illegal_correction_projection_active = True
        self._illegal_correction_blackout_pending = False
        self._illegal_correction_physical_squares = correction_squares
        status_message = (
            "Projecting the illegally removed square in red until entry or "
            "fallback blackout."
            if len(correction_squares) == 1
            else (
                "Projecting both illegal move squares in red until entry "
                "or fallback blackout."
                if len(correction_squares) == 2
                else (
                    f"Projecting {len(correction_squares)} correction "
                    "squares in red until entry or fallback blackout."
                )
            )
        )
        self._projector_status.setText(status_message)
        reprojection = (
            self._illegal_correction_last_projected_move == logical_squares
        )
        self._illegal_correction_last_projected_move = logical_squares
        diagnostic_details: dict[str, object] = {
            "generation": self._illegal_correction_generation,
            "physical_squares": [
                [row, column] for row, column in correction_squares
            ],
        }
        if len(logical_squares) == 2:
            diagnostic_details["logical_move"] = [
                square_name(logical_squares[0]),
                square_name(logical_squares[1]),
            ]
        else:
            diagnostic_details["logical_squares"] = [
                square_name(square) for square in logical_squares
            ]
        self._record_runtime_diagnostic(
            (
                "illegal-correction-reprojected"
                if reprojection
                else "illegal-correction-projected"
            ),
            status_message,
            details=diagnostic_details,
            include_images=True,
        )
        generation = self._illegal_correction_generation
        QTimer.singleShot(
            _ILLEGAL_CORRECTION_FALLBACK_MILLISECONDS,
            lambda: self._begin_illegal_correction_observation_if_current(
                generation,
                "fallback",
            ),
        )

    def _observe_illegal_correction_activity(self) -> None:
        if (
            not self._illegal_correction_projection_active
            or not self._board_edge_indicator_active
        ):
            return
        status_message = (
            "Hand entered the board; red correction is returning to black "
            "before restoration verification."
        )
        self._projector_status.setText(status_message)
        self._record_runtime_diagnostic(
            "illegal-correction-hand-entered",
            status_message,
            details={
                "generation": self._illegal_correction_generation,
                "physical_squares": [
                    [row, column]
                    for row, column
                    in self._illegal_correction_physical_squares
                ],
            },
            include_images=True,
        )
        self._begin_illegal_correction_observation("boundary-entry")

    def _begin_illegal_correction_observation_if_current(
        self,
        generation: int,
        reason: str,
    ) -> None:
        if generation != self._illegal_correction_generation:
            return
        self._begin_illegal_correction_observation(reason)

    def _begin_illegal_correction_observation(
        self,
        reason: str = "manual",
    ) -> None:
        if not self._illegal_correction_projection_active:
            return
        generation = self._illegal_correction_generation
        self._illegal_correction_projection_active = False
        self._illegal_correction_blackout_pending = True
        self._suspend_board_edge_activity_indicator()
        self._projector_window.show_black()
        self._alignment_monitor.set_black()
        self._reference_move_tracker.reset_activity()
        status_message = (
            "Red correction removed while projector black settles "
            f"({reason})."
        )
        self._projector_status.setText(status_message)
        self._record_runtime_diagnostic(
            "illegal-correction-blackout-started",
            status_message,
            details={"generation": generation, "reason": reason},
            include_images=True,
        )
        QTimer.singleShot(
            1000,
            lambda: self._finish_illegal_correction_blackout(generation),
        )

    def _finish_illegal_correction_blackout(self, generation: int) -> None:
        if (
            generation != self._illegal_correction_generation
            or not self._illegal_correction_blackout_pending
        ):
            return
        self._illegal_correction_blackout_pending = False
        self._reference_move_tracker.reset_activity()
        CameraWindow._request_starting_position_probe(self)
        status_message = (
            "Projector black settled; verifying the physical correction."
        )
        self._projector_status.setText(status_message)
        self._record_runtime_diagnostic(
            "illegal-correction-verification-ready",
            status_message,
            details={"generation": generation},
            include_images=True,
        )

    def _request_starting_position_probe(self) -> None:
        self._occupancy_detector.reset_observations()
        self._gameplay_confirmation_occupied_ui = None
        self._gameplay_occupancy_refresh_pending = True

    def _finish_move_projection(self) -> None:
        if self._projector_window.output_mode != "move":
            return
        self._projector_window.show_black()
        self._alignment_monitor.set_black()
        self._projector_status.setText(
            "Move indication finished; projector returned to black."
        )

    def _toggle_physical_reconciliation(self) -> None:
        if not _RECONCILIATION_ENABLED:
            self._cancel_disabled_reconciliation()
            return
        if self._reconciliation_requested:
            self._accept_current_physical_reconciliation()
            return
        if (
            self._calibration_result is None
            or not self._piece_synchronizer.initialized
        ):
            _show_message(
                self,
                "Physical-board reconciliation",
                "A calibrated board and accepted position are required.",
            )
            return
        self._begin_physical_reconciliation(
            "Reconciliation started; checking stable physical occupancy."
        )

    def _accept_current_physical_reconciliation(self) -> None:
        _target_position, lichess_game = (
            self._physical_reconciliation_target()
        )
        if self._latest_frame is None or self._calibration_result is None:
            _show_message(
                self,
                "Stop reconciliation",
                "A calibrated current camera frame is required before the "
                "board can be accepted.",
            )
            return
        if lichess_game is not None and self._lichess_player_color is None:
            _show_message(
                self,
                "Stop reconciliation",
                "Lichess game metadata is not available yet. Wait for the "
                "connection update, then try again.",
            )
            return
        self._queue_clean_reconciliation_reference_capture()

    def _queue_clean_reconciliation_reference_capture(self) -> None:
        if not self._reconciliation_requested:
            raise RuntimeError(
                "Clean reference capture requires active reconciliation."
            )
        self._reconciliation_reference_acceptance_pending = True
        self._reconciliation_blackout_generation += 1
        generation = self._reconciliation_blackout_generation
        self._reconciliation_blackout_pending = True
        self._black_projector()
        self._occupancy_detector.reset()
        self._reference_move_tracker.reset_activity()
        self._board_widget.set_reconciliation_squares(())
        self._piece_status.setText(
            "Current position accepted; keep the board clear while a clean "
            "move reference is captured."
        )
        self._occupancy_status.setText(
            "Waiting for projector black and camera exposure to settle."
        )
        self._projector_status.setText(
            "Reconciliation marks removed; clean reference capture pending."
        )
        QTimer.singleShot(
            1000,
            lambda: self._finish_reconciliation_blackout(generation),
        )

    def _begin_physical_reconciliation(
        self,
        occupancy_message: str,
    ) -> bool:
        if not _RECONCILIATION_ENABLED:
            self._cancel_disabled_reconciliation()
            return False
        vision_discontinuity(self, "Physical reconciliation.")
        self._reconciliation_requested = True
        self._reconciliation_blackout_pending = True
        self._reconciliation_reference_acceptance_pending = False
        self._reconciliation_blackout_generation += 1
        generation = self._reconciliation_blackout_generation
        self._reconcile_button.setText("Stop reconciliation")
        self._board_widget.set_illegal_source(None)
        self._board_widget.set_guidance_move(None)
        self._board_widget.set_reconciliation_squares(())
        CameraWindow._clear_rejected_move(self)
        self._black_projector()
        self._occupancy_detector.reset()
        self._reference_move_tracker.reset_activity()
        self._occupancy_status.setText(occupancy_message)
        self._piece_status.setText(
            "Keep the board clear while mismatching squares are checked."
        )
        QTimer.singleShot(
            1000,
            lambda: self._finish_reconciliation_blackout(generation),
        )
        return True

    def _cancel_disabled_reconciliation(self) -> None:
        self._reconciliation_requested = False
        self._reconciliation_blackout_pending = False
        self._reconciliation_reference_acceptance_pending = False
        self._reconciliation_blackout_generation += 1
        self._reconcile_button.setText("Reconcile physical board")
        self._reconcile_button.setEnabled(False)
        self._board_widget.set_reconciliation_squares(())
        if self._projector_window.output_mode == "reconciliation":
            self._black_projector()
            self._alignment_monitor.set_black()
        self._occupancy_status.setText(
            "Physical reconciliation is temporarily disabled."
        )
        self._piece_status.setText(
            "Reconciliation mismatch projection is temporarily disabled."
        )

    def _lichess_resync_target(self) -> LichessGameFull | None:
        game = self._latest_lichess_game
        if (
            self._lichess_worker is None
            or self._lichess_disconnect_requested
            or self._lichess_player_color is None
            or game is None
            or game.game_id != self._lichess_game_id
            or _can_start_new_lichess_game(game.state)
        ):
            return None
        return game

    def _request_lichess_resync(self) -> None:
        if self._lichess_resync_game_id is not None:
            self._piece_status.setText("Resyncing: match the physical pieces to the Lichess board.")
            return
        game = self._lichess_resync_target()
        if game is None:
            self._piece_status.setText("Lichess resync requires an active connected game.")
            return
        self._begin_lichess_resync(game, manual=True)

    def _begin_lichess_resync(self, game: LichessGameFull, *, manual: bool = False) -> None:
        if (
            self._latest_frame is None
            or self._calibration_result is None
            or not self._camera_geometry_ready
            or self._calibrator.active
            or self._exclusive_board_diagnostic_active
            or self._board_orientation_needs_detection
            or self._piece_side_orientation_needs_detection
        ):
            if manual:
                self._piece_status.setText("Lichess resync requires a calibrated, oriented live camera view.")
            return
        if (
            self._lichess_submission_thread is not None
            or self._pending_promotion_selection is not None
            or self._reset_to_start_requested
        ):
            if manual:
                self._piece_status.setText("Finish the pending submission, promotion, or board reset before resyncing.")
            return
        self._cancel_lichess_guidance_activity()
        self._black_projector()
        self._occupancy_detector.reset_observations()
        self._reference_move_tracker.reset_activity()
        self._gameplay_confirmation_occupied_ui = None
        self._last_projected_lichess_uci = None
        self._board_widget.set_guidance_move(None)
        self._board_widget.set_illegal_source(None)
        self._lichess_resync_game_id = game.game_id
        self._lichess_resync_last_frame = self._latest_frame
        self._lichess_resync_ready_at = monotonic() + 1.0
        self._piece_status.setText("Resyncing: match the physical pieces to the Lichess board.")

    def _cancel_lichess_resync(self, message: str) -> None:
        self._lichess_resync_game_id = None
        self._lichess_resync_last_frame = None
        self._occupancy_detector.reset_observations()
        self._board_widget.set_reconciliation_squares(())
        self._piece_status.setText(message)

    def _verify_lichess_resync(self, game: LichessGameFull, update: OccupancyUpdate) -> None:
        result = update.result
        prediction = self._occupancy_detector.latest
        if result is None or prediction is None or self._piece_side_orientation_needs_detection:
            self._occupancy_status.setText("Lichess resync is waiting for a verified board observation.")
            return
        position, last_move = _lichess_board_state(game.state)
        model = self._occupancy_detector.model
        confidence = model.colour_confidence_threshold
        colours: dict[Square, PieceColorLabel] = {}
        for square in result.occupied_squares:
            probability = prediction.white[square]
            if probability >= confidence:
                colours[square] = "white"
            elif probability <= 1.0 - confidence:
                colours[square] = "black"
        comparison = compare_physical_occupancy(position, result.occupied_squares, colours)
        self._board_widget.set_occupied_squares(result.occupied_squares)
        self._board_widget.set_reconciliation_squares(comparison.mismatch_squares)
        self._piece_status.setText(comparison.message)
        if not comparison.matches:
            return
        threshold = model.occupancy_threshold
        margin = model.occupancy_uncertainty
        if not np.where(
            result.labels == "occupied",
            prediction.occupancy >= threshold + margin,
            (result.labels == "empty") & (prediction.occupancy <= threshold - margin),
        ).all():
            self._occupancy_status.setText("Lichess resync is waiting for clear occupancy on every square.")
            return
        self._complete_physical_reconciliation(position, game, "Lichess resync complete; camera tracking resumed.")
        self._lichess_resync_game_id = None
        self._lichess_resync_last_frame = None
        self._board_widget.set_last_move(last_move)
        self._update_turn_indicator()

    def _start_automatic_lichess_reconciliation(self) -> None:
        if self._lichess_resync_game_id is not None:
            return
        if (
            self._pending_lichess_local_move is not None
            or self._lichess_submission_thread is not None
        ):
            return
        game = self._lichess_resync_target()
        if game is None:
            return
        controller = self._lichess_game_controller
        if controller is not None and controller.game_id == game.game_id:
            pending = controller.pending_moves
            if controller.state != "reconciliation-required" and not (
                len(pending) >= 2
                or (pending and controller.physical_turn == self._lichess_player_color)
            ):
                return
        self._begin_lichess_resync(game)

    def _update_physical_reconciliation(
        self,
        physically_occupied: frozenset[tuple[int, int]],
    ) -> None:
        target_position, lichess_game = self._physical_reconciliation_target()
        if getattr(
            self,
            "_reconciliation_reference_acceptance_pending",
            False,
        ):
            self._complete_physical_reconciliation(
                target_position,
                lichess_game,
                "Current physical position accepted; clean move reference "
                "captured.",
            )
            return
        observed_colors: (
            dict[tuple[int, int], PieceColorLabel] | None
        ) = None
        if (
            self._latest_frame is not None
            and self._calibration_result is not None
        ):
            observed_colors = {
                square: classification.label
                for square, classification in (
                    self._reference_move_tracker.classify_piece_colors(
                        self._latest_frame,
                        self._calibration_result.mapping.camera_grid,
                        self._board_quarter_turns,
                        physically_occupied,
                    )
                ).items()
            }
        result = compare_physical_occupancy(
            target_position,
            physically_occupied,
            observed_colors,
        )
        self._board_widget.set_occupied_squares(physically_occupied)
        self._board_widget.set_reconciliation_squares(
            result.mismatch_squares
        )
        self._piece_status.setText(result.message)
        if result.matches:
            if self._latest_frame is None or self._calibration_result is None:
                raise RuntimeError(
                    "Reconciliation matched without a calibrated frame."
                )
            if lichess_game is not None:
                if self._lichess_player_color is None:
                    self._occupancy_status.setText(
                        "Lichess game metadata is not available yet; "
                        "reconciliation will retry."
                    )
                    return
            self._complete_physical_reconciliation(
                target_position,
                lichess_game,
                "Reconciliation complete; accepted reference replaced.",
            )
            return
        successor_matches = (
            CameraWindow._reconciliation_legal_successor_matches(
                self,
                lichess_game,
                physically_occupied,
                observed_colors,
            )
        )
        if (
            len(successor_matches) == 1
            and lichess_game is not None
            and CameraWindow._begin_reconciled_local_reply_submission(
                self,
                target_position,
                lichess_game,
                successor_matches[0],
            )
        ):
            return
        self._occupancy_status.setText(
            "Reconciliation found multiple matching legal replies; restore "
            "the current Lichess position."
            if len(successor_matches) > 1
            else "Reconciliation found mismatching physical squares."
        )
        if self._calibration_result is None or not self._open_projector():
            self._projector_status.setText(
                "Reconciliation mismatches are listed in the UI, but no "
                "calibrated projector is available."
            )
            return
        physical_squares = tuple(
            self._physical_board_square(*square)
            for square in result.mismatch_squares
        )
        try:
            self._projector_window.show_reconciliation(physical_squares)
        except (RuntimeError, ValueError) as error:
            self._projector_status.setText(
                f"Reconciliation projection failed: {error}"
            )
            return
        self._alignment_monitor.set_paused("physical-board reconciliation")
        self._projector_status.setText(
            "Projecting all occupancy mismatches in red for 2 seconds."
        )
        QTimer.singleShot(2000, self._finish_reconciliation_projection)

    def _reconciliation_legal_successor_matches(
        self,
        lichess_game: LichessGameFull | None,
        physically_occupied: frozenset[tuple[int, int]],
        observed_colors: dict[tuple[int, int], PieceColorLabel] | None,
    ) -> tuple[LegalSuccessorMatch, ...]:
        if (
            lichess_game is None
            or self._lichess_player_color is None
            or self._lichess_client is None
            or self._lichess_submission_thread is not None
            or self._pending_lichess_local_move is not None
            or self._pending_promotion_selection is not None
            or lichess_game.state.status != "started"
        ):
            return ()
        server_game = LegalGame(lichess_game.state.fen)
        if (
            server_game.status.is_game_over
            or server_game.status.turn != self._lichess_player_color
        ):
            return ()
        return matching_legal_successors(
            lichess_game.state.fen,
            physically_occupied,
            observed_colors,
            allow_promotion=self._promotion_mode == "auto-queen",
        )

    def _begin_reconciled_local_reply_submission(
        self,
        target_position: Position,
        lichess_game: LichessGameFull,
        match: LegalSuccessorMatch,
    ) -> bool:
        if (
            self._latest_frame is None
            or self._calibration_result is None
            or self._lichess_player_color is None
            or self._lichess_client is None
            or self._lichess_submission_thread is not None
            or self._pending_lichess_local_move is not None
        ):
            return False
        controller = LichessGameController(
            lichess_game.game_id,
            lichess_game.initial_fen,
            self._lichess_player_color,
            self._lichess_opponent_name,
            physical_fen=lichess_game.state.fen,
        )
        update = controller.accept_server_history(lichess_game.state.moves)
        if update.state != "synchronized":
            return False
        move = (match.signature.source, match.signature.destination)
        self._reference_move_tracker.stage_accepted_reference(
            self._latest_frame,
            self._calibration_result.mapping.camera_grid,
            self._board_quarter_turns,
            move,
        )
        self._piece_synchronizer.restore(target_position)
        self._legal_game = LegalGame(lichess_game.state.fen)
        self._lichess_game_controller = controller
        self._cancel_offline_recovery_for_lichess()
        self._board_widget.set_pieces(target_position)
        self._board_widget.set_occupied_squares(target_position)
        self._board_widget.set_reconciliation_squares(())
        self._persist_piece_position(target_position)
        self._lichess_sync_status.setText(update.message)
        self._reconciliation_requested = False
        self._reconciliation_blackout_pending = False
        self._reconciliation_reference_acceptance_pending = False
        self._reconciliation_blackout_generation += 1
        self._reconcile_button.setText("Reconcile physical board")
        self._black_projector()
        self._occupancy_detector.reset()
        self._occupancy_status.setText(
            "Unique legal reply recognized during reconciliation."
        )
        return self._begin_lichess_local_move_submission(
            move,
            match.signature.uci,
            match.result,
        )

    def _complete_physical_reconciliation(
        self,
        target_position: Position,
        lichess_game: LichessGameFull | None,
        completion_message: str,
    ) -> None:
        if self._latest_frame is None or self._calibration_result is None:
            raise RuntimeError(
                "Reconciliation completed without a calibrated frame."
            )
        adopted_controller: LichessGameController | None = None
        synchronization_message: str | None = None
        if lichess_game is not None:
            if self._lichess_player_color is None:
                raise RuntimeError(
                    "Reconciliation completed without Lichess player metadata."
                )
            adopted_controller = LichessGameController(
                lichess_game.game_id,
                lichess_game.initial_fen,
                self._lichess_player_color,
                self._lichess_opponent_name,
                physical_fen=lichess_game.state.fen,
            )
            update = adopted_controller.accept_server_history(
                lichess_game.state.moves
            )
            if update.state not in ("synchronized", "game-complete"):
                raise RuntimeError(
                    "The reconciled Lichess history did not attach: "
                    f"{update.message}"
                )
            synchronization_message = update.message
        self._reference_move_tracker.set_reference(
            self._latest_frame,
            self._calibration_result.mapping.camera_grid,
            self._board_quarter_turns,
        )
        if lichess_game is not None and adopted_controller is not None:
            self._piece_synchronizer.restore(target_position)
            self._legal_game = LegalGame(lichess_game.state.fen)
            self._lichess_game_controller = adopted_controller
            self._cancel_offline_recovery_for_lichess()
            self._board_widget.set_pieces(target_position)
            self._board_widget.set_occupied_squares(target_position)
            self._persist_piece_position(target_position)
            if synchronization_message is not None:
                self._lichess_sync_status.setText(synchronization_message)
        self._persist_move_reference()
        self._reconciliation_requested = False
        self._reconciliation_blackout_pending = False
        self._reconciliation_reference_acceptance_pending = False
        self._reconciliation_blackout_generation += 1
        self._reconcile_button.setText("Reconcile physical board")
        self._black_projector()
        self._occupancy_detector.reset()
        self._reference_move_tracker.reset_activity()
        self._board_widget.set_reconciliation_squares(())
        self._occupancy_status.setText(completion_message)
        self._piece_status.setText(
            "Clean move reference captured; make the first move to determine "
            "whose turn it is."
            if (
                self._game_mode == "offline-game"
                and getattr(
                    self,
                    "_offline_turn_inference_pending",
                    False,
                )
            )
            else _accepted_position_message(self._legal_game)
            if self._game_mode == "offline-game"
            else "Physical and UI piece positions are synchronized."
        )

    def _physical_reconciliation_target(
        self,
    ) -> tuple[Position, LichessGameFull | None]:
        game = self._latest_lichess_game
        if game is not None and game.game_id == self._lichess_game_id:
            position, _ = _lichess_board_state(game.state)
            return position, game
        return self._piece_synchronizer.position, None

    def _finish_reconciliation_projection(self) -> None:
        if self._projector_window.output_mode != "reconciliation":
            return
        self._reconciliation_blackout_generation += 1
        generation = self._reconciliation_blackout_generation
        self._reconciliation_blackout_pending = True
        self._projector_window.show_black()
        self._alignment_monitor.set_black()
        self._occupancy_detector.reset()
        self._projector_status.setText(
            "Reconciliation projection finished; waiting for projector black "
            "to settle."
        )
        QTimer.singleShot(
            1000,
            lambda: self._finish_reconciliation_blackout(generation),
        )

    def _finish_reconciliation_blackout(self, generation: int) -> None:
        if (
            generation != self._reconciliation_blackout_generation
            or not self._reconciliation_requested
        ):
            return
        self._reconciliation_blackout_pending = False
        self._occupancy_detector.reset()
        self._projector_status.setText(
            "Projector is black; checking reconciliation occupancy again."
        )

    def _set_board_flipped(self, flipped: bool) -> None:
        self._board_flipped = flipped
        self._board_widget.set_flipped(flipped)
        self._lichess_board_widget.set_flipped(flipped)
        self._settings.setValue(_BOARD_FLIPPED_SETTING, flipped)
        CameraWindow._arrange_lichess_player_rows(self)

    def _arrange_lichess_player_rows(self) -> None:
        players = (
            (self._lichess_black_player, self._lichess_black_clock),
            (self._lichess_white_player, self._lichess_white_clock),
        )
        (top_player, top_clock), (bottom_player, bottom_clock) = (
            players[::-1] if self._board_flipped else players
        )
        top = self._lichess_top_player_layout
        bottom = self._lichess_bottom_player_layout
        for layout in (top, bottom):
            while layout.count():
                layout.takeAt(0)
        top.addWidget(top_player)
        top.addStretch(1)
        top.addWidget(self._lichess_connection_button)
        top.addStretch(1)
        top.addWidget(top_clock)
        bottom.addWidget(bottom_player)
        bottom.addStretch(1)
        bottom.addWidget(bottom_clock)

    def _physical_board_square(
        self,
        row: int,
        column: int,
    ) -> tuple[int, int]:
        return rotate_square(
            row,
            column,
            self._board_quarter_turns,
        )

    def _restore_piece_position(self) -> None:
        encoded = str(self._settings.value(_PIECE_POSITION_SETTING, ""))
        if not encoded:
            return
        try:
            entries = json.loads(encoded)
            if not isinstance(entries, list):
                raise ValueError("Saved piece position must be a list.")
            position: Position = {}
            for entry in entries:
                if (
                    not isinstance(entry, list)
                    or len(entry) != 3
                    or not isinstance(entry[0], int)
                    or not isinstance(entry[1], int)
                    or not isinstance(entry[2], str)
                    or entry[2] not in "KQRBNPkqrbnp"
                ):
                    raise ValueError("Saved piece position entry is invalid.")
                position[(entry[0], entry[1])] = cast(PieceCode, entry[2])
            self._piece_synchronizer.restore(position)
            self._board_widget.set_pieces(position)
        except (json.JSONDecodeError, ValueError):
            self._settings.remove(_PIECE_POSITION_SETTING)
            self._settings.sync()

    def _persist_piece_position(self, position: Position) -> None:
        if not position:
            return
        encoded = json.dumps(
            [
                [row, column, piece]
                for (row, column), piece in sorted(position.items())
            ],
            separators=(",", ":"),
        )
        if str(self._settings.value(_PIECE_POSITION_SETTING, "")) == encoded:
            return
        self._settings.setValue(_PIECE_POSITION_SETTING, encoded)
        self._settings.sync()

    def _restore_game_mode(self) -> None:
        saved_fen = str(
            self._settings.value(
                _LEGAL_GAME_FEN_SETTING,
                self._legal_game.fen,
            )
        )
        try:
            restored = LegalGame(saved_fen)
        except ValueError as error:
            self._game_mode = "diagnostic"
            self._offline_mode_recovery_error = (
                f"The saved Offline legal game is invalid: {error}"
            )
            return
        camera_paused = getattr(self, "_offline_camera_paused", False)
        if not camera_paused and (
            not self._piece_synchronizer.initialized
            or restored.position != self._piece_synchronizer.position
        ):
            self._game_mode = "diagnostic"
            self._pending_offline_restore_game = restored
            self._automatic_start_reset_recovery = True
            self._activate_offline_after_reset = True
            return
        self._legal_game = restored
        self._game_mode = "offline-game"
        if camera_paused:
            self._board_widget.set_pieces(restored.position)
        self._offline_turn_inference_pending = _stored_boolean(
            self._settings.value(
                _OFFLINE_TURN_INFERENCE_SETTING,
                False,
            ),
            False,
        )
        self._pending_offline_games = (
            _inferred_offline_games(self._piece_synchronizer.position)
            if self._offline_turn_inference_pending
            else None
        )
        restore_saved_offline_clock = getattr(
            self, "_restore_saved_offline_clock", None
        )
        if restore_saved_offline_clock is not None:
            restore_saved_offline_clock()
        self._startup_offline_reference_refresh_pending = not camera_paused

    def _start_pending_offline_reference_refresh(self) -> None:
        if not self._startup_offline_reference_refresh_pending:
            return
        self._startup_offline_reference_refresh_pending = False
        if not _RECONCILIATION_ENABLED:
            self._cancel_disabled_reconciliation()
            return
        self._begin_physical_reconciliation(
            "Restored Offline game; checking physical occupancy against the "
            "saved position."
        )

    def _persist_game_state(self) -> None:
        self._settings.setValue(_GAME_MODE_SETTING, self._game_mode)
        self._settings.setValue(_LEGAL_GAME_FEN_SETTING, self._legal_game.fen)
        self._settings.setValue(
            _OFFLINE_CAMERA_PAUSED_SETTING, getattr(self, "_offline_camera_paused", False)
        )
        self._settings.setValue(
            _OFFLINE_TURN_INFERENCE_SETTING,
            getattr(self, "_offline_turn_inference_pending", False),
        )
        self._persist_offline_clock()
        self._settings.sync()

    def _restore_saved_offline_clock(self) -> None:
        initial_time_ms = (
            self._offline_clock.initial_time_ms
            + self._offline_clock.increment_ms
        )
        white_time_ms = max(
            0,
            _stored_integer(
                self._settings.value(
                    _OFFLINE_CLOCK_WHITE_TIME_SETTING, initial_time_ms
                ),
                initial_time_ms,
            ),
        )
        black_time_ms = max(
            0,
            _stored_integer(
                self._settings.value(
                    _OFFLINE_CLOCK_BLACK_TIME_SETTING, initial_time_ms
                ),
                initial_time_ms,
            ),
        )
        has_started = _stored_boolean(
            self._settings.value(
                _OFFLINE_CLOCK_HAS_STARTED_SETTING, False
            ),
            False,
        )
        self._offline_clock.restore(
            white_time_ms,
            black_time_ms,
            self._legal_game.status.turn,
            has_started=has_started,
        )

    def _game_mode_changed(self, index: int) -> None:
        CameraWindow._clear_offline_board_selection(self)
        self._offline_resync_confirmation = None
        vision_discontinuity(self, "Game mode changed.")
        selected = str(self._game_mode_selector.itemData(index))
        if selected == "diagnostic":
            self._activate_board_setup_mode()
            return
        if selected != "offline-game":
            raise ValueError(f"Unknown game mode: {selected}")
        position = self._piece_synchronizer.position
        camera_paused = getattr(self, "_offline_camera_paused", False)
        if camera_paused or position == self._legal_game.position:
            self._game_mode = "offline-game"
            if camera_paused:
                self._board_widget.set_pieces(self._legal_game.position)
                self._board_widget.set_occupied_squares(self._legal_game.position)
                self._occupancy_status.setText(_OFFLINE_CAMERA_PAUSED_MESSAGE)
            self._sync_game_mode_actions()
            self._persist_game_state()
            self._update_turn_indicator()
            self._piece_status.setText(
                f"Offline legal game enabled; "
                f"{self._legal_game.status.turn} to move."
            )
            return
        self._game_mode_selector.blockSignals(True)
        self._game_mode_selector.setCurrentIndex(
            1 if self._game_mode == "offline-game" else 0
        )
        self._game_mode_selector.blockSignals(False)
        self._sync_game_mode_actions()
        self._update_turn_indicator()
        self._pending_offline_restore_game = LegalGame(
            self._legal_game.fen
        )
        if self._offline_mode_recovery_error is not None:
            self._show_offline_mode_recovery_dialog()
        else:
            self._begin_automatic_offline_start_reset()

    def _begin_automatic_offline_start_reset(self) -> None:
        self._automatic_start_reset_recovery = True
        self._activate_offline_after_reset = True
        if (
            self._latest_frame is not None
            and self._calibration_result is not None
        ):
            self._reset_pieces_to_start()
        else:
            self._piece_status.setText(
                "Waiting for a calibrated camera to check for the standard "
                "starting position."
            )

    def _report_pending_startup_offline_recovery(self) -> None:
        if (
            self._automatic_start_reset_recovery
            or (
                self._pending_offline_restore_game is None
                and self._offline_mode_recovery_error is None
            )
        ):
            return
        message = (
            self._offline_mode_recovery_error
            or "A saved Offline game requires recovery. Select Offline mode "
            "to choose a recovery action."
        )
        self._piece_status.setText(message)
        self._record_runtime_diagnostic(
            "offline-recovery-pending",
            message,
        )

    def _show_offline_mode_recovery_dialog(self) -> None:
        target = self._pending_offline_restore_game
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.NoIcon)
        dialog.setWindowTitle("Offline game position mismatch")
        explanation = (
            self._offline_mode_recovery_error
            or "The saved Offline legal position does not match the "
            "accepted physical position."
        )
        dialog.setText(explanation)
        dialog.setInformativeText(
            "Choose how to recover. No saved state will be changed until "
            "you select an option."
        )
        restore_button = dialog.addButton(
            "Restore saved offline position",
            QMessageBox.ButtonRole.AcceptRole,
        )
        restore_button.setEnabled(target is not None)
        reset_button = dialog.addButton(
            "Reset to starting position",
            QMessageBox.ButtonRole.ActionRole,
        )
        setup_button = dialog.addButton(
            "Start Offline game from current position",
            QMessageBox.ButtonRole.ActionRole,
        )
        cancel_button = dialog.addButton(
            QMessageBox.StandardButton.Cancel
        )
        dialog.setDefaultButton(cancel_button)
        dialog.exec()
        clicked = dialog.clickedButton()
        if clicked is restore_button and target is not None:
            self._begin_offline_position_restore(target)
        elif clicked is reset_button:
            self._pending_offline_restore_game = None
            self._offline_mode_recovery_error = None
            self._automatic_start_reset_recovery = False
            self._activate_offline_after_reset = True
            if (
                self._latest_frame is not None
                and self._calibration_result is not None
            ):
                self._reset_pieces_to_start()
            else:
                self._piece_status.setText(
                    "Waiting for a calibrated camera before verifying the "
                    "starting position."
                )
        elif clicked is setup_button:
            self._start_offline_game_from_current_position()
        else:
            self._game_mode_selector.blockSignals(True)
            self._game_mode_selector.setCurrentIndex(
                1 if self._game_mode == "offline-game" else 0
            )
            self._game_mode_selector.blockSignals(False)
            self._sync_game_mode_actions()

    def _run_generated_position_collection(self) -> None:
        CameraWindow._run_exclusive_board_diagnostic(
            self, "Generated-position collection",
            self._vision_tools.collect_generated_positions,
        )

    def _run_exclusive_board_diagnostic(
        self, title: str, run: Callable[[], None],
    ) -> None:
        if any((
            self._lichess_submission_thread,
            self._lichess_game_action_thread,
            self._lichess_ai_creation_thread,
        )):
            _show_message(
                self, title,
                "Wait for the current Lichess request to finish, then try again.",
            )
            return

        self._exclusive_board_diagnostic_active = True
        paused_status = f"Gameplay detection paused during {title.lower()}."
        try:
            if self._calibrator.active:
                self._cancel_projector_calibration()
            if self._lichess_worker is not None and not self._lichess_disconnect_requested:
                self._toggle_lichess_connection()
            self._lichess_game_controller = None
            self._latest_lichess_game = None
            self._latest_lichess_state = None
            self._last_projected_lichess_uci = None
            self._clear_pending_lichess_local_move()
            self._clear_lichess_game_information()
            self._refresh_lichess_layout()
            self._cancel_lichess_guidance_activity()
            self._cancel_local_move_projection()
            self._projector_window.show_black()
            self._alignment_monitor.set_paused(title)
            if self._pending_promotion_selection is not None:
                self._fail_promotion_selection(f"Promotion cancelled for {title.lower()}.")
            if self._reconciliation_requested or self._reconciliation_blackout_pending:
                self._cancel_disabled_reconciliation()
            self._reset_to_start_requested = False
            self._board_widget.set_guidance_move(None)
            self._activate_board_setup_mode()
            self._reset_occupancy(paused_status)
            run()
        finally:
            self._exclusive_board_diagnostic_active = False
            if self._occupancy_status.text() == paused_status:
                self._occupancy_status.setText(
                    "Diagnostic closed; waiting for physical board detection."
                )

    def _saved_collection_projection_grid(self) -> tuple[Path, FloatArray] | None:
        index = self._projector_selector.currentIndex()
        if not 0 <= index < len(self._screens):
            return None
        screen = self._screens[index]
        geometry = screen.geometry()
        return self._calibration_store.load_projection_fallback(
            projector_name=screen.name(),
            projector_resolution=(geometry.width(), geometry.height()),
        )

    def _activate_board_setup_mode(self) -> None:
        CameraWindow._clear_offline_board_selection(self)
        self._offline_resync_confirmation = None
        offline_clock = getattr(self, "_offline_clock", None)
        if offline_clock is not None:
            offline_clock.pause()
            self._persist_offline_clock()
        self._pending_offline_restore_game = None
        self._offline_mode_recovery_error = None
        self._offline_restore_requested = False
        self._startup_offline_reference_refresh_pending = False
        self._automatic_start_reset_recovery = False
        self._activate_offline_after_reset = False
        self._offline_turn_inference_pending = False
        self._pending_offline_games = None
        self._game_mode = "diagnostic"
        self._projector_window.set_edge_clocks(
            None,
            None,
            board_quarter_turns=self._board_quarter_turns,
        )
        self._game_mode_selector.blockSignals(True)
        self._game_mode_selector.setCurrentIndex(0)
        self._game_mode_selector.blockSignals(False)
        self._sync_game_mode_actions()
        self._board_widget.set_illegal_source(None)
        self._board_widget.set_reconciliation_squares(())
        CameraWindow._clear_rejected_move(self)
        self._update_turn_indicator()
        self._refresh_offline_clock_display()
        self._piece_status.setText(
            "Board setup / diagnostic mode accepts unambiguous relocations."
        )

    def _start_offline_game_from_current_position(self) -> None:
        position = self._piece_synchronizer.position
        if not position:
            self._piece_status.setText(
                "Cannot start an Offline game before a physical position "
                "has been accepted."
            )
            return
        is_standard_position = position == standard_position()
        CameraWindow._refresh_approved_board_model(self)
        CameraWindow._refresh_approved_obstruction_model(self)
        pending_games = (
            None
            if is_standard_position
            else _inferred_offline_games(position)
        )
        self._pending_offline_restore_game = None
        self._offline_mode_recovery_error = None
        self._offline_restore_requested = False
        self._automatic_start_reset_recovery = False
        self._activate_offline_after_reset = False
        self._offline_camera_paused = False
        self._legal_game = (
            LegalGame() if pending_games is None else pending_games[0]
        )
        self._pending_offline_games = pending_games
        self._offline_turn_inference_pending = pending_games is not None
        offline_clock = getattr(self, "_offline_clock", None)
        if offline_clock is not None:
            offline_clock.reset(self._legal_game.status.turn)
        self._game_mode = "offline-game"
        self._game_mode_selector.blockSignals(True)
        self._game_mode_selector.setCurrentIndex(1)
        self._game_mode_selector.blockSignals(False)
        self._sync_game_mode_actions()
        self._board_widget.set_illegal_source(None)
        self._board_widget.set_reconciliation_squares(())
        CameraWindow._clear_rejected_move(self)
        self._reference_move_tracker.reset_activity()
        self._persist_game_state()
        self._update_turn_indicator()
        if self._begin_physical_reconciliation(
            "Current Offline position accepted; preparing a clean move "
            "reference."
        ):
            self._queue_clean_reconciliation_reference_capture()

    def _begin_offline_position_restore(self, target: LegalGame) -> None:
        vision_discontinuity(self, "Saved Offline position restoration.")
        self._pending_offline_restore_game = None
        self._offline_mode_recovery_error = None
        self._automatic_start_reset_recovery = False
        self._activate_offline_after_reset = False
        self._offline_turn_inference_pending = False
        self._pending_offline_games = None
        self._legal_game = target
        restore_saved_offline_clock = getattr(
            self, "_restore_saved_offline_clock", None
        )
        if restore_saved_offline_clock is not None:
            restore_saved_offline_clock()
        self._game_mode = "offline-game"
        self._offline_restore_requested = True
        self._game_mode_selector.blockSignals(True)
        self._game_mode_selector.setCurrentIndex(1)
        self._game_mode_selector.blockSignals(False)
        self._sync_game_mode_actions()
        self._persist_game_state()
        self._update_turn_indicator()
        self._black_projector()
        self._occupancy_detector.reset()
        self._piece_status.setText(
            "Restore the physical board to the saved Offline legal position."
        )
        self._occupancy_status.setText(
            "Checking physical occupancy against the saved offline game."
        )

    def _can_confirm_offline_board(self) -> bool:
        return (
            self._game_mode == "offline-game"
            and (
                self._offline_camera_paused
                or getattr(self, "_illegal_board_change_needs_confirmation", False)
            )
            and self._lichess_game_controller is None
            and not self._exclusive_board_diagnostic_active
            and not self._reset_to_start_requested
            and not self._activate_offline_after_reset
            and not self._offline_restore_requested
            and not self._reconciliation_requested
            and self._pending_promotion_selection is None
        )

    def _request_offline_board_confirmation(self) -> None:
        if not CameraWindow._can_confirm_offline_board(self):
            self._piece_status.setText("Board confirmation is only available during Offline recovery.")
            return
        if (
            self._latest_frame is None
            or self._calibration_result is None
            or not self._camera_geometry_ready
            or self._calibrator.active
            or self._board_orientation_needs_detection
            or self._piece_side_orientation_needs_detection
        ):
            self._piece_status.setText("Board confirmation needs a live, verified camera grid and known orientation.")
            return
        CameraWindow._clear_offline_board_selection(self)
        self._offline_resync_confirmation = self._legal_game.fen, self._board_quarter_turns
        self._offline_resync_last_frame = self._latest_frame
        self._occupancy_detector.reset_observations()
        self._piece_status.setText("Physical board confirmed; waiting for a fresh, clear camera frame.")

    def _apply_offline_board_confirmation(self, update: OccupancyUpdate) -> bool:
        confirmation = getattr(self, "_offline_resync_confirmation", None)
        if confirmation is None:
            return False
        self._offline_resync_confirmation = None
        if (
            confirmation != (self._legal_game.fen, self._board_quarter_turns)
            or self._piece_side_orientation_needs_detection
        ):
            self._piece_status.setText("Board confirmation cancelled: the position or orientation changed.")
            return True
        confirming_correction = getattr(self, "_illegal_board_change_needs_confirmation", False)
        if confirming_correction and (
            update.result is None
            or update.result.unknown_count
            or update.result.occupied_squares != self._legal_game.position.keys()
            or not CameraWindow._offline_occupancy_agrees_with_latest(self, update.result)
        ):
            self._piece_status.setText(
                "Board confirmation did not verify matching occupancy. Check the board and try again."
            )
            return True
        try:
            CameraWindow._finish_offline_position_restore(self, operator_confirmed=True)
        except (ValueError, cv2.error) as error:
            self._occupancy_status.setText(f"Camera tracking could not replace the reference: {error}")
            return True
        if confirming_correction:
            CameraWindow._clear_rejected_move(self)
            self._illegal_correction_last_projected_move = None
            self._record_runtime_diagnostic(
                "illegal-correction-restored",
                "Operator confirmed the accepted piece layout; fresh occupancy matched.",
                include_images=True,
            )
        return True

    def _offline_occupancy_agrees_with_latest(self, result: OccupancyResult) -> bool:
        model = self._occupancy_detector.model
        threshold = model.occupancy_threshold
        uncertainty = model.occupancy_uncertainty
        return bool(np.where(
            result.labels == "occupied",
            result.scores >= threshold + uncertainty,
            result.scores <= threshold - uncertainty,
        ).all())

    def _verify_offline_camera_resync(self, update: OccupancyUpdate) -> None:
        result = update.result
        if update.state != "stable" or result is None or result.unknown_count:
            self._occupancy_status.setText(
                "Camera tracking paused: waiting for stable occupancy on all squares."
            )
            return
        occupied = result.occupied_squares
        if (
            occupied == self._legal_game.position.keys()
            and not CameraWindow._offline_occupancy_agrees_with_latest(self, result)
        ):
            self._occupancy_status.setText(
                "Camera tracking paused: the latest frame does not confirm the match."
            )
            return
        self._update_offline_position_restore(occupied)

    def _cancel_offline_recovery_for_lichess(self) -> None:
        self._offline_resync_confirmation = None
        if not (
            self._reset_to_start_requested
            or self._activate_offline_after_reset
            or self._automatic_start_reset_recovery
            or self._offline_restore_requested
            or self._startup_offline_reference_refresh_pending
            or self._pending_offline_restore_game is not None
        ):
            return
        self._reset_to_start_requested = False
        self._startup_offline_reference_refresh_pending = False
        self._activate_offline_after_reset = False
        self._automatic_start_reset_recovery = False
        self._offline_restore_requested = False
        self._pending_offline_restore_game = None
        self._offline_mode_recovery_error = None
        self._occupancy_detector.reset()
        self._reference_move_tracker.reset_activity()
        self._record_runtime_diagnostic(
            "lichess-offline-recovery-cancelled",
            "Active Lichess synchronization cancelled stale Offline recovery.",
        )

    def _update_offline_position_restore(
        self,
        occupied: frozenset[tuple[int, int]],
    ) -> None:
        target_position = self._legal_game.position
        target_occupied = frozenset(target_position)
        discrepancies = tuple(sorted(occupied ^ target_occupied))
        self._board_widget.set_reconciliation_squares(discrepancies)
        if discrepancies:
            names = ", ".join(square_name(square) for square in discrepancies)
            self._piece_status.setText(
                f"Restore the saved Offline legal position; check {names}."
            )
            self._occupancy_status.setText(
                "Saved offline position does not yet match the physical board."
            )
            return
        CameraWindow._finish_offline_position_restore(self)

    def _finish_offline_position_restore(self, *, operator_confirmed: bool = False) -> None:
        target_position = self._legal_game.position
        if self._latest_frame is None or self._calibration_result is None:
            raise RuntimeError(
                "Offline restoration completed without a calibrated frame."
            )
        self._reference_move_tracker.set_reference(
            self._latest_frame,
            self._calibration_result.mapping.camera_grid,
            self._board_quarter_turns,
        )
        self._piece_synchronizer.restore(target_position)
        self._offline_restore_requested = False
        camera_resync = getattr(self, "_offline_camera_paused", False)
        if camera_resync:
            self._offline_camera_paused = False
            self._offline_resync_last_frame = None
            self._offline_resync_confirmation = None
        self._board_widget.set_pieces(target_position)
        self._board_widget.set_occupied_squares(target_position)
        self._board_widget.set_reconciliation_squares(())
        self._persist_piece_position(target_position)
        self._persist_move_reference()
        self._persist_game_state()
        self._piece_status.setText(
            f"Offline legal game restored; "
            f"{self._legal_game.status.turn} to move."
        )
        if operator_confirmed:
            status = "Physical board confirmed by operator; camera tracking resumed."
        elif camera_resync:
            status = "Physical board matches the UI; camera tracking resumed."
        else:
            status = "Saved offline position confirmed; move reference replaced."
        self._occupancy_status.setText(status)

    def _toggle_lichess_connection(self) -> None:
        if self._lichess_worker is not None:
            self._lichess_disconnect_requested = True
            self._lichess_connection_button.setEnabled(False)
            self._lichess_connection_button.setText("Disconnecting...")
            self._lichess_status.setText(
                "Disconnecting from Lichess after the current keep-alive."
            )
            self._lichess_worker.request_stop()
            return
        try:
            client = LichessReadOnlyClient.from_environment()
        except LichessConfigurationError as error:
            self._lichess_status.setText(str(error))
            return
        thread = QThread(self)
        worker = LichessConnectionWorker(client)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.status_changed.connect(
            self._lichess_connection_status_changed
        )
        worker.account_event_received.connect(
            self._lichess_account_event_received
        )
        worker.game_event_received.connect(
            self._lichess_game_event_received
        )
        worker.ongoing_games_received.connect(
            self._lichess_ongoing_games_received
        )
        worker.failed.connect(self._lichess_connection_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._lichess_thread_finished)
        thread.finished.connect(thread.deleteLater)
        self._lichess_thread = thread
        self._lichess_worker = worker
        self._lichess_client = client
        self._lichess_disconnect_requested = False
        self._lichess_connection_button.setText("Connecting...")
        self._lichess_connection_button.setEnabled(False)
        self._lichess_status.setText("Connecting to Lichess...")
        self._record_runtime_diagnostic(
            "lichess-connect-requested",
            "Connecting to Lichess.",
        )
        thread.start()

    def _start_new_lichess_game(self) -> None:
        if not _can_start_new_lichess_game(self._latest_lichess_state):
            self._lichess_status.setText(
                "Finish the active Lichess game before starting a new one."
            )
            return
        if self._lichess_ai_creation_thread is not None:
            return
        if self._pending_created_lichess_game_id is not None:
            return
        stored_color = str(
            self._settings.value(_LICHESS_AI_COLOR_SETTING, "white")
        )
        color: AiChallengeColor = (
            cast(AiChallengeColor, stored_color)
            if stored_color in ("white", "black", "random")
            else "white"
        )
        (
            clock_enabled,
            clock_limit,
            clock_increment,
        ) = _stored_lichess_ai_clock(self._settings)
        dialog = LichessAiGameDialog(
            level=_stored_integer(
                self._settings.value(_LICHESS_AI_LEVEL_SETTING, 4),
                4,
            ),
            color=color,
            clock_enabled=clock_enabled,
            clock_limit_seconds=clock_limit,
            clock_increment_seconds=clock_increment,
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        _save_lichess_ai_defaults(self._settings, *dialog.preferences)
        level, color, clock_limit, clock_increment = dialog.configuration
        if self._lichess_worker is None:
            self._toggle_lichess_connection()
            if self._lichess_worker is None:
                return
        client = self._lichess_client
        if client is None:
            raise RuntimeError(
                "Lichess connected without an authenticated client."
            )
        thread = QThread(self)
        worker = LichessAiGameCreationWorker(
            client,
            level=level,
            color=color,
            clock_limit_seconds=clock_limit,
            clock_increment_seconds=clock_increment,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.created.connect(self._lichess_ai_game_created)
        worker.rejected.connect(self._lichess_ai_game_creation_rejected)
        worker.uncertain.connect(self._lichess_ai_game_creation_uncertain)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._lichess_ai_creation_finished)
        thread.finished.connect(thread.deleteLater)
        self._lichess_ai_creation_thread = thread
        self._lichess_ai_creation_worker = worker
        self._start_new_lichess_game_button.setEnabled(False)
        self._lichess_status.setText(
            f"Creating Lichess AI level {level} game..."
        )
        thread.start()

    def _lichess_ai_game_created(self, game_id: str) -> None:
        self._pending_created_lichess_game_id = game_id
        self._remember_lichess_game_selection(game_id)
        if self._lichess_worker is not None:
            self._lichess_worker.select_game(game_id)
        message = (
            f"Lichess AI game {game_id} created; waiting for its snapshot."
        )
        self._lichess_status.setText(message)
        self._record_runtime_diagnostic(
            "lichess-ai-game-created",
            message,
            details={"game_id": game_id},
        )

    def _lichess_ai_game_creation_rejected(self, message: str) -> None:
        self._pending_created_lichess_game_id = None
        self._lichess_status.setText(message)
        self._record_runtime_diagnostic(
            "lichess-ai-game-creation-rejected",
            message,
        )

    def _lichess_ai_game_creation_uncertain(self, message: str) -> None:
        self._pending_created_lichess_game_id = None
        status = f"Lichess AI game creation outcome is uncertain. {message}"
        self._lichess_status.setText(status)
        self._record_runtime_diagnostic(
            "lichess-ai-game-creation-uncertain",
            status,
        )

    def _lichess_ai_creation_finished(self) -> None:
        self._lichess_ai_creation_thread = None
        self._lichess_ai_creation_worker = None
        self._start_new_lichess_game_button.setEnabled(
            self._pending_created_lichess_game_id is None
            and _can_start_new_lichess_game(self._latest_lichess_state)
        )
        if self._close_pending:
            QTimer.singleShot(0, self.close)

    def _offer_lichess_draw(self) -> None:
        self._start_lichess_game_action("offer-draw")

    def _accept_lichess_draw(self) -> None:
        self._start_lichess_game_action("accept-draw")

    def _decline_lichess_draw(self) -> None:
        self._start_lichess_game_action("decline-draw")

    def _confirm_lichess_resignation(self) -> None:
        if _confirm(
            self,
            "Resign Lichess game",
            "Resign the current Lichess game?",
        ):
            self._start_lichess_game_action("resign")

    def _confirm_lichess_abort(self) -> None:
        if _confirm(
            self,
            "Abort Lichess game",
            "Abort the current Lichess game?",
        ):
            self._start_lichess_game_action("abort")

    def _start_lichess_game_action(
        self,
        action: LichessGameAction,
    ) -> None:
        if (
            self._lichess_client is None
            or self._lichess_game_id is None
            or _can_start_new_lichess_game(self._latest_lichess_state)
            or self._lichess_game_action_thread is not None
        ):
            self._lichess_status.setText(
                "The Lichess game control is not available."
            )
            return
        thread = QThread(self)
        worker = LichessGameActionWorker(
            self._lichess_client,
            self._lichess_game_id,
            action,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.succeeded.connect(self._lichess_game_action_succeeded)
        worker.rejected.connect(self._lichess_game_action_rejected)
        worker.uncertain.connect(self._lichess_game_action_uncertain)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._lichess_game_action_finished)
        thread.finished.connect(thread.deleteLater)
        self._lichess_game_action_thread = thread
        self._lichess_game_action_worker = worker
        self._pending_lichess_game_action = action
        self._update_lichess_game_control_buttons()
        description = "draw offer" if action == "offer-draw" else "resignation"
        self._lichess_status.setText(
            f"Submitting Lichess {description}..."
        )
        thread.start()

    def _lichess_game_action_succeeded(
        self,
        game_id: str,
        action: str,
    ) -> None:
        if action == "offer-draw":
            self._draw_offer_game_id = game_id
            message = "Lichess draw offer submitted."
        elif action == "accept-draw":
            self._responded_draw_offer_game_id = game_id
            applied = self._apply_authoritative_lichess_terminal_result(
                game_id,
                status="draw",
                winner=None,
                result="1/2-1/2",
            )
            message = (
                "Lichess draw offer accepted; result 1/2-1/2."
                if applied
                else "Lichess draw offer accepted; awaiting final game "
                "state."
            )
        elif action == "decline-draw":
            self._responded_draw_offer_game_id = game_id
            message = "Lichess draw offer declined."
        elif action == "abort":
            self._abort_requested_game_id = game_id
            message = "Lichess abort submitted; awaiting final game state."
        else:
            self._resign_requested_game_id = game_id
            result = self._apply_successful_lichess_resignation(game_id)
            message = (
                f"Lichess resignation accepted; result {result}."
                if result is not None
                else "Lichess resignation submitted; awaiting final game "
                "state."
            )
        self._pending_lichess_game_action = None
        self._lichess_status.setText(message)
        self._record_runtime_diagnostic(
            "lichess-game-action-succeeded",
            message,
            details={"game_id": game_id, "action": action},
        )
        self._update_lichess_game_control_buttons()

    def _apply_successful_lichess_resignation(
        self,
        game_id: str,
    ) -> Literal["1-0", "0-1"] | None:
        state = self._latest_lichess_state
        game = self._latest_lichess_game
        player_color = self._lichess_player_color
        if (
            game_id != self._lichess_game_id
            or state is None
            or game is None
            or game.game_id != game_id
            or player_color not in ("white", "black")
        ):
            return None
        winner: PlayerColor = (
            "black" if player_color == "white" else "white"
        )
        result: Literal["1-0", "0-1"] = (
            "1-0" if winner == "white" else "0-1"
        )
        applied = self._apply_authoritative_lichess_terminal_result(
            game_id,
            status="resign",
            winner=winner,
            result=result,
        )
        return result if applied else None

    def _apply_authoritative_lichess_terminal_result(
        self,
        game_id: str,
        *,
        status: str,
        winner: PlayerColor | None,
        result: Literal["1-0", "0-1", "1/2-1/2"],
    ) -> bool:
        state = self._latest_lichess_state
        game = self._latest_lichess_game
        if (
            game_id != self._lichess_game_id
            or state is None
            or game is None
            or game.game_id != game_id
        ):
            return False
        terminal_state = replace(
            state,
            status=status,
            winner=winner,
            result=result,
        )
        terminal_game = replace(game, state=terminal_state)
        self._latest_lichess_state = terminal_state
        self._latest_lichess_game = terminal_game
        self._update_lichess_board(terminal_state)
        self._update_lichess_game_information(
            terminal_game,
            clocks_available=self._lichess_clocks_available,
        )
        return True

    def _lichess_game_action_rejected(
        self,
        game_id: str,
        action: str,
        message: str,
    ) -> None:
        self._pending_lichess_game_action = None
        self._lichess_status.setText(message)
        self._record_runtime_diagnostic(
            "lichess-game-action-rejected",
            message,
            details={"game_id": game_id, "action": action},
        )
        self._update_lichess_game_control_buttons()

    def _lichess_game_action_uncertain(
        self,
        game_id: str,
        action: str,
        message: str,
    ) -> None:
        self._pending_lichess_game_action = None
        self._lichess_status.setText(
            f"Lichess {action} outcome is uncertain. {message}"
        )
        self._record_runtime_diagnostic(
            "lichess-game-action-uncertain",
            message,
            details={"game_id": game_id, "action": action},
        )
        self._update_lichess_game_control_buttons()

    def _update_lichess_game_control_buttons(self) -> None:
        active = (
            self._lichess_client is not None
            and self._lichess_game_id is not None
            and self._latest_lichess_state is not None
            and not _can_start_new_lichess_game(self._latest_lichess_state)
        )
        idle = (
            self._lichess_game_action_thread is None
            and self._pending_lichess_game_action is None
        )
        own_draw_offer = False
        opponent_draw_offer = False
        if (
            self._lichess_draw_offer_state_available
            and self._latest_lichess_state is not None
            and self._lichess_player_color is not None
        ):
            own_draw_offer, opponent_draw_offer = (
                _lichess_draw_offer_flags(
                    self._latest_lichess_state,
                    self._lichess_player_color,
                )
            )
        self._lichess_draw_button.setVisible(not opponent_draw_offer)
        self._lichess_accept_draw_button.setVisible(opponent_draw_offer)
        self._lichess_decline_draw_button.setVisible(opponent_draw_offer)
        self._lichess_draw_button.setEnabled(
            active
            and idle
            and not own_draw_offer
            and self._draw_offer_game_id != self._lichess_game_id
        )
        self._lichess_accept_draw_button.setEnabled(
            active
            and idle
            and opponent_draw_offer
            and self._responded_draw_offer_game_id != self._lichess_game_id
        )
        self._lichess_decline_draw_button.setEnabled(
            active
            and idle
            and opponent_draw_offer
            and self._responded_draw_offer_game_id != self._lichess_game_id
        )
        self._lichess_abort_button.setEnabled(
            active
            and idle
            and _can_abort_lichess_game(self._latest_lichess_game)
            and self._abort_requested_game_id != self._lichess_game_id
        )
        self._lichess_resign_button.setEnabled(
            active
            and idle
            and self._resign_requested_game_id != self._lichess_game_id
        )

    def _update_authoritative_draw_offer_state(
        self,
        state: LichessGameState,
    ) -> None:
        if (
            not self._lichess_draw_offer_state_available
            or self._lichess_player_color is None
            or self._lichess_game_id is None
        ):
            return
        own_draw_offer, opponent_draw_offer = _lichess_draw_offer_flags(
            state,
            self._lichess_player_color,
        )
        if own_draw_offer:
            self._draw_offer_game_id = self._lichess_game_id
        elif self._pending_lichess_game_action != "offer-draw":
            self._draw_offer_game_id = None
        if not opponent_draw_offer:
            self._responded_draw_offer_game_id = None

    def _mark_lichess_game_finished(self, game_id: str | None) -> None:
        if (
            game_id is not None
            and self._lichess_game_id is not None
            and game_id != self._lichess_game_id
        ):
            return
        state = self._latest_lichess_state
        if state is None or _can_start_new_lichess_game(state):
            return
        finished_state = replace(state, status="finished")
        self._latest_lichess_state = finished_state
        if (
            self._latest_lichess_game is not None
            and self._latest_lichess_game.game_id == self._lichess_game_id
        ):
            self._latest_lichess_game = replace(
                self._latest_lichess_game,
                state=finished_state,
            )

    def _ignore_lichess_stream_events(self) -> bool:
        return (
            getattr(self, "_exclusive_board_diagnostic_active", False)
            or getattr(self, "_lichess_disconnect_requested", False)
        )

    def _lichess_ongoing_games_received(self, value: object) -> None:
        if CameraWindow._ignore_lichess_stream_events(self):
            return
        if not isinstance(value, tuple) or not all(
            isinstance(game, OngoingGame) for game in value
        ):
            raise TypeError("Ongoing Lichess games must be a tuple.")
        self._show_lichess_connected()
        games = cast(tuple[OngoingGame, ...], value)
        remembered = self._preferred_lichess_game_id
        self._lichess_game_selector.blockSignals(True)
        self._lichess_game_selector.clear()
        current = self._latest_lichess_game
        if (
            current is not None
            and current.state.result != "*"
            and remembered in (None, current.game_id)
        ):
            self._last_lichess_game_prompt_ids = None
            self._lichess_game_selector.addItem(
                f"{current.game_id}: {_lichess_terminal_status(current.state)}",
                current.game_id,
            )
            for game in games:
                if game.game_id != current.game_id:
                    self._lichess_game_selector.addItem(_ongoing_game_label(game), game.game_id)
            self._lichess_game_selector.setEnabled(
                any(game.game_id != current.game_id for game in games)
            )
            selected = current.game_id
            self._start_new_lichess_game_button.setEnabled(
                self._lichess_ai_creation_thread is None
                and self._pending_created_lichess_game_id is None
            )
        elif not games:
            self._mark_lichess_game_finished(self._lichess_game_id)
            self._last_lichess_game_prompt_ids = None
            self._lichess_game_selector.addItem(
                "No ongoing games",
                None,
            )
            self._lichess_game_selector.setEnabled(False)
            selected: str | None = None
            if (
                self._latest_lichess_game is None
                or not _can_start_new_lichess_game(
                    self._latest_lichess_game.state
                )
            ):
                self._clear_lichess_game_information()
            self._start_new_lichess_game_button.setEnabled(
                self._lichess_ai_creation_thread is None
                and self._pending_created_lichess_game_id is None
            )
        elif len(games) == 1:
            self._last_lichess_game_prompt_ids = None
            game = games[0]
            if remembered and remembered != game.game_id:
                self._lichess_game_selector.addItem(
                    "Previously selected game is not ongoing",
                    None,
                )
                self._lichess_game_selector.addItem(
                    _ongoing_game_label(game),
                    game.game_id,
                )
                self._lichess_game_selector.setEnabled(True)
                selected = None
            else:
                self._lichess_game_selector.addItem(
                    _ongoing_game_label(game),
                    game.game_id,
                )
                self._lichess_game_selector.setEnabled(False)
                selected = game.game_id
                if not remembered:
                    self._remember_lichess_game_selection(game.game_id)
        else:
            self._lichess_game_selector.addItem(
                "Select an ongoing game...",
                None,
            )
            for game in games:
                self._lichess_game_selector.addItem(
                    _ongoing_game_label(game),
                    game.game_id,
                )
            matching_index = self._lichess_game_selector.findData(
                remembered
            )
            if matching_index > 0:
                self._lichess_game_selector.setCurrentIndex(
                    matching_index
                )
                selected = remembered
            else:
                selected = None
                game_ids = frozenset(game.game_id for game in games)
                if self._last_lichess_game_prompt_ids != game_ids:
                    self._last_lichess_game_prompt_ids = game_ids
                    selected = self._choose_lichess_game(games)
                    if selected is not None:
                        self._lichess_game_selector.setCurrentIndex(
                            self._lichess_game_selector.findData(selected)
                        )
                        self._remember_lichess_game_selection(selected)
            self._lichess_game_selector.setEnabled(True)
        self._lichess_game_selector.blockSignals(False)
        self._rebuild_lichess_games_menu()
        if self._lichess_worker is not None:
            self._lichess_worker.select_game(
                selected or getattr(self, "_pending_created_lichess_game_id", None)
            )

    def _choose_lichess_game(
        self,
        games: tuple[OngoingGame, ...],
    ) -> str | None:
        dialog = LichessGameSelectionDialog(games, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return dialog.selected_game_id

    def _lichess_game_selection_changed(self, index: int) -> None:
        game_id = self._lichess_game_selector.itemData(index)
        resync_game_id = getattr(self, "_lichess_resync_game_id", None)
        if resync_game_id is not None and game_id != resync_game_id:
            self._cancel_lichess_resync("Lichess resync cancelled: another game was selected.")
        if self._lichess_worker is not None:
            self._lichess_worker.select_game(
                game_id if isinstance(game_id, str) else None
            )
        if isinstance(game_id, str):
            self._remember_lichess_game_selection(game_id)
            self._lichess_status.setText(
                f"Selected Lichess game {game_id}; awaiting snapshot."
            )
            if game_id != self._lichess_game_id:
                self._clear_lichess_game_information(
                    "Loading selected Lichess game information."
                )
        self._rebuild_lichess_games_menu()

    def _remember_lichess_game_selection(self, game_id: str) -> None:
        self._preferred_lichess_game_id = game_id
        self._settings.setValue(_LICHESS_GAME_SETTING, game_id)
        self._settings.sync()

    def _lichess_connection_status_changed(self, message: str) -> None:
        if message.startswith("Connected to Lichess"):
            self._show_lichess_connected()
        if (
            message in (
                "Connected to Lichess by polling; waiting for a game.",
                "Connected to Lichess; waiting for an active game.",
            )
            and self._latest_lichess_game is not None
            and _can_start_new_lichess_game(
                self._latest_lichess_game.state
            )
            and self._latest_lichess_game.state.result != "*"
        ):
            message = _lichess_polling_snapshot_message(
                LichessPollingSnapshot(
                    self._latest_lichess_game,
                    self._lichess_clocks_available,
                )
            )
        self._lichess_status.setText(message)
        self._record_runtime_diagnostic(
            "lichess-connection-status",
            message,
        )

    def _show_lichess_connected(self) -> None:
        if self._lichess_disconnect_requested:
            return
        self._lichess_connection_button.setText("Disconnect")
        self._lichess_connection_button.setEnabled(True)

    def _lichess_connection_failed(self, message: str) -> None:
        self._lichess_status.setText(message)
        self._record_runtime_diagnostic(
            "lichess-connection-failed",
            message,
        )

    def _lichess_account_event_received(self, event: object) -> None:
        if CameraWindow._ignore_lichess_stream_events(self):
            return
        if not isinstance(event, AccountGameEvent):
            return
        if event.event_type == "gameStart":
            if event.game_id == self._pending_created_lichess_game_id:
                self._pending_created_lichess_game_id = None
            if event.game_id != self._lichess_game_id:
                self._detection_timing.reset_pending_motion()
                self._lichess_game_controller = None
                self._latest_lichess_game = None
                self._last_projected_lichess_uci = None
                self._draw_offer_game_id = None
                self._responded_draw_offer_game_id = None
                self._lichess_draw_offer_state_available = False
                self._abort_requested_game_id = None
                self._resign_requested_game_id = None
                self._clear_lichess_game_information(
                    "Loading Lichess game information."
                )
                CameraWindow._set_board_flipped(self, event.color == "black")
            self._lichess_game_id = event.game_id
            self._lichess_player_color = event.color
            self._lichess_opponent_name = event.opponent_name
            self._start_new_lichess_game_button.setEnabled(False)
            self._update_lichess_game_control_buttons()
            self._lichess_status.setText(
                f"Lichess game {event.game_id} started as "
                f"{event.color} against {event.opponent_name}; loading state."
            )
        else:
            message = f"Lichess game {event.game_id} finished."
            if event.game_id == self._lichess_game_id:
                self._mark_lichess_game_finished(event.game_id)
                self._start_new_lichess_game_button.setEnabled(True)
                game = self._latest_lichess_game
                if game is not None and game.state.status == "outoftime":
                    message = _lichess_terminal_status(game.state) + "."
            self._update_lichess_game_control_buttons()
            self._lichess_status.setText(message)
        self._record_runtime_diagnostic(
            "lichess-account-event",
            f"{event.event_type} for game {event.game_id}.",
        )

    def _lichess_game_event_received(self, event: object) -> None:
        if CameraWindow._ignore_lichess_stream_events(self):
            return
        current = self._latest_lichess_game
        if (
            current is not None
            and current.state.status == "outoftime"
            and current.state.result != "*"
        ):
            incoming = event.game if isinstance(event, LichessPollingSnapshot) else event
            if (
                isinstance(incoming, LichessGameFull)
                and incoming.game_id == current.game_id
                and not _can_start_new_lichess_game(incoming.state)
            ) or (
                isinstance(incoming, LichessGameState)
                and not _can_start_new_lichess_game(incoming)
            ):
                return
        if isinstance(event, LichessPollingSnapshot):
            if (
                event.game.game_id
                == self._pending_created_lichess_game_id
            ):
                self._pending_created_lichess_game_id = None
            self._lichess_draw_offer_state_available = False
            self._update_lichess_board(event.game.state)
            self._update_lichess_synchronization(event.game)
            self._update_lichess_game_information(
                event.game,
                clocks_available=event.clocks_available,
            )
            self._start_new_lichess_game_button.setEnabled(
                _can_start_new_lichess_game(event.game.state)
            )
            self._update_lichess_game_control_buttons()
            self._lichess_status.setText(
                _lichess_polling_snapshot_message(event)
            )
        elif isinstance(event, LichessGameFull):
            if event.game_id == self._pending_created_lichess_game_id:
                self._pending_created_lichess_game_id = None
            self._lichess_draw_offer_state_available = True
            self._update_lichess_board(event.state)
            self._update_lichess_synchronization(event)
            self._update_authoritative_draw_offer_state(event.state)
            self._update_lichess_game_information(
                event,
                clocks_available=True,
            )
            self._start_new_lichess_game_button.setEnabled(
                _can_start_new_lichess_game(event.state)
            )
            self._update_lichess_game_control_buttons()
            self._lichess_status.setText(
                f"Lichess game {event.game_id}: "
                f"{event.white.name} (White) vs "
                f"{event.black.name} (Black). "
                f"{_lichess_game_state_message(event.state)}"
            )
        elif isinstance(event, LichessGameState):
            self._update_lichess_board(event)
            self._update_lichess_synchronization_state(event)
            self._update_authoritative_draw_offer_state(event)
            if self._latest_lichess_game is not None:
                self._update_lichess_game_information(
                    self._latest_lichess_game,
                    clocks_available=self._lichess_clocks_available,
                )
            self._start_new_lichess_game_button.setEnabled(
                _can_start_new_lichess_game(event)
            )
            self._update_lichess_game_control_buttons()
            self._lichess_status.setText(
                _lichess_game_state_message(event)
            )
        else:
            return
        self._record_runtime_diagnostic(
            "lichess-game-state",
            self._lichess_status.text(),
        )

    def _update_lichess_board(self, state: LichessGameState) -> None:
        self._latest_lichess_state = state
        if (
            self._latest_lichess_game is not None
            and self._latest_lichess_game.game_id == self._lichess_game_id
        ):
            self._latest_lichess_game = replace(
                self._latest_lichess_game,
                state=state,
            )
        position, last_move = _lichess_board_state(state)
        self._lichess_board_widget.set_pieces(position)
        self._lichess_board_widget.set_occupied_squares(position)
        self._lichess_board_widget.set_last_move(last_move)
        self._update_turn_indicator()

    def _clear_lichess_game_information(
        self,
        status: str = "No active Lichess game information.",
    ) -> None:
        reader = getattr(self, "_browser_clock_reader", None)
        if reader is not None:
            reader.stop()
            self._browser_clock_reader = None
        status_label = getattr(self, "_browser_clock_status", None)
        if status_label is not None:
            status_label.setText("Lichess clocks: browser reading inactive.")
        self._lichess_clocks_available = False
        self._lichess_clock_snapshot_monotonic = None
        self._lichess_clock_display = None
        self._projector_window.set_edge_clocks(
            None,
            None,
            board_quarter_turns=self._board_quarter_turns,
        )
        self._lichess_black_player.setText("Black: --")
        self._lichess_black_clock.setText("Black clock: --:--")
        self._lichess_white_player.setText("White: --")
        self._lichess_white_clock.setText("White clock: --:--")
        self._lichess_game_information_status.setText(status)
        action = getattr(self, "_current_lichess_game_action", None)
        if isinstance(action, QAction):
            action.setEnabled(self._latest_lichess_game is not None)

    def _update_lichess_game_information(
        self,
        game: LichessGameFull,
        *,
        clocks_available: bool,
    ) -> None:
        self._lichess_clocks_available = clocks_available
        self._lichess_clock_snapshot_monotonic = (
            monotonic()
            if clocks_available
            and not _can_start_new_lichess_game(game.state)
            else None
        )
        (
            black_player,
            _black_clock,
            white_player,
            _white_clock,
            status,
        ) = _lichess_game_information(
            game,
            clocks_available=clocks_available,
        )
        self._lichess_black_player.setText(black_player)
        self._lichess_white_player.setText(white_player)
        self._lichess_game_information_status.setText(status)
        CameraWindow._refresh_lichess_clock_display(self, snapshot_updated=True)
        action = getattr(self, "_current_lichess_game_action", None)
        if isinstance(action, QAction):
            action.setEnabled(True)

    def _displayed_lichess_game(self) -> LichessGameFull | None:
        game = self._latest_lichess_game
        baseline = self._lichess_clock_snapshot_monotonic
        if game is None or baseline is None:
            return game
        elapsed_ms = int(max(0.0, monotonic() - baseline) * 1000)
        return replace(
            game,
            state=_displayed_lichess_clock_state(
                game.state,
                elapsed_ms=elapsed_ms,
                clocks_available=self._lichess_clocks_available,
            ),
        )

    def _configure_offline_clock(
        self,
        enabled: bool,
        initial_minutes: int,
        increment_seconds: int,
    ) -> None:
        timing_changed = (
            initial_minutes != self._offline_clock_initial_minutes
            or increment_seconds != self._offline_clock_increment_seconds
        )
        self._offline_clock_enabled = enabled
        self._offline_clock_initial_minutes = initial_minutes
        self._offline_clock_increment_seconds = increment_seconds
        if timing_changed:
            self._offline_clock.configure(
                initial_minutes * 60_000,
                increment_seconds * 1000,
            )
        elif not enabled:
            self._offline_clock.pause()
        self._settings.setValue(_OFFLINE_CLOCK_ENABLED_SETTING, enabled)
        self._settings.setValue(
            _OFFLINE_CLOCK_INITIAL_MINUTES_SETTING, initial_minutes
        )
        self._settings.setValue(
            _OFFLINE_CLOCK_INCREMENT_SECONDS_SETTING, increment_seconds
        )
        self._persist_offline_clock()
        self._settings.sync()
        self._refresh_offline_clock_display()
        self._update_projected_turn_indicator()

    def _persist_offline_clock(self) -> None:
        snapshot = self._offline_clock.snapshot()
        self._settings.setValue(
            _OFFLINE_CLOCK_WHITE_TIME_SETTING, snapshot.white_time_ms
        )
        self._settings.setValue(
            _OFFLINE_CLOCK_BLACK_TIME_SETTING, snapshot.black_time_ms
        )
        self._settings.setValue(
            _OFFLINE_CLOCK_HAS_STARTED_SETTING, snapshot.has_started
        )

    def _start_or_pause_offline_clock(self) -> None:
        snapshot = self._offline_clock.snapshot()
        if snapshot.running:
            self._offline_clock.pause()
        else:
            self._offline_clock.start(self._legal_game.status.turn)
        self._persist_offline_clock()
        self._settings.sync()
        self._refresh_offline_clock_display()

    def _reset_offline_clock(self) -> None:
        self._offline_clock.reset(self._legal_game.status.turn)
        self._persist_offline_clock()
        self._settings.sync()
        self._refresh_offline_clock_display()

    def _offline_clock_move_accepted(self) -> None:
        if self._offline_undo_game is not self._legal_game:
            self._offline_undo_game = self._legal_game
            self._offline_undo_clocks.clear()
        self._offline_undo_clocks.append(self._offline_clock.snapshot())
        if not self._offline_clock_enabled:
            return
        if self._legal_game.status.is_game_over:
            self._offline_clock.pause()
        else:
            self._offline_clock.accept_move(self._legal_game.status.turn)
        self._persist_offline_clock()

    def _projected_illegal_move_player(self) -> PlayerColor | None:
        if getattr(self, "_illegal_board_change_needs_confirmation", False):
            return None
        if (
            getattr(self, "_last_rejected_move", None) is None
            and not getattr(self, "_illegal_board_change_squares", ())
        ):
            return None
        return self._illegal_move_clock_player

    def _refresh_offline_clock_display(self) -> None:
        if not hasattr(self, "_offline_clock_panel"):
            return
        visible = (
            self._offline_clock_enabled
            and self._game_mode == "offline-game"
            and self._latest_lichess_state is None
        )
        self._offline_clock_panel.setVisible(visible)
        if not visible:
            return
        snapshot = self._offline_clock.snapshot()
        self._offline_white_clock.setText(
            _format_lichess_clock(snapshot.white_time_ms)
        )
        self._offline_black_clock.setText(
            _format_lichess_clock(snapshot.black_time_ms)
        )
        status = self._legal_game.status
        if snapshot.expired_player is not None:
            self._offline_clock_status.setText(
                f"{snapshot.expired_player.title()} flag fell"
            )
        elif status.is_game_over:
            self._offline_clock_status.setText(f"Game over: {status.result}")
        elif snapshot.running:
            self._offline_clock_status.setText(
                f"{snapshot.active_player.title()} running"
            )
        else:
            self._offline_clock_status.setText("Paused")
        can_start = (
            not self._offline_turn_inference_pending
            and not status.is_game_over
            and snapshot.expired_player is None
        )
        self._offline_clock_button.setEnabled(
            snapshot.running or can_start
        )
        self._offline_clock_button.setText(
            "Pause" if snapshot.running else "Start"
        )
        result = (
            status.result
            if status.result in ("1-0", "0-1", "1/2-1/2")
            else snapshot.result
        )
        self._projector_window.set_edge_clocks(
            _format_projected_lichess_clock(snapshot.white_time_ms),
            _format_projected_lichess_clock(snapshot.black_time_ms),
            board_quarter_turns=self._board_quarter_turns,
            result=cast(
                Literal["1-0", "0-1", "1/2-1/2"] | None,
                result,
            ),
            expired_player=snapshot.expired_player,
            last_move=_projected_last_move(self._legal_game.last_move_notation, status.turn),
            illegal_player=CameraWindow._projected_illegal_move_player(self),
        )

    def _refresh_lichess_clock_display(self, *, snapshot_updated: bool = False) -> None:
        game = self._displayed_lichess_game()
        if game is None:
            return
        display = getattr(self, "_lichess_clock_display", None)
        if _can_start_new_lichess_game(game.state):
            if not snapshot_updated:
                return
            self._lichess_clock_display = None
            information = _lichess_game_information(
                game, clocks_available=self._lichess_clocks_available,
            )
            self._lichess_black_clock.setText(information[1])
            self._lichess_white_clock.setText(information[3])
            self._update_projected_lichess_clocks(game)
            return
        if not snapshot_updated and self._lichess_clock_snapshot_monotonic is None and display is None:
            return
        browser_clocks, reason = CameraWindow._browser_clock_values(self, game)
        status = getattr(self, "_browser_clock_status", None)
        if status is not None:
            status.setText(
                "Lichess clocks: browser (opponent above)."
                if browser_clocks is not None
                else f"Lichess clocks: estimated ({reason})."
                if self._lichess_clocks_available
                else "Lichess clocks: no current source."
            )
        white_precision = black_precision = 0
        targets = None
        if browser_clocks is not None:
            white_ms, white_precision = _browser_clock_milliseconds(browser_clocks.white)
            black_ms, black_precision = _browser_clock_milliseconds(browser_clocks.black)
            targets = (white_ms, black_ms)
        elif self._lichess_clocks_available:
            targets = _lichess_display_clock_times(game.state)
        now = monotonic()
        if display is not None and display.game_id == game.game_id:
            display = display.advance(game.state.turn, now, targets)
        elif targets is not None:
            display = _LichessClockDisplay(game.game_id, game.state.turn, now, *targets)
        else:
            self._lichess_clock_display = None
            self._lichess_black_clock.setText("Black clock: --:--")
            self._lichess_white_clock.setText("White clock: --:--")
            self._update_projected_lichess_clocks(game)
            return
        self._lichess_clock_display = display
        self._lichess_black_clock.setText(
            f"Black clock: {_format_live_lichess_clock(display.black_ms, black_precision, projected=False)}"
        )
        self._lichess_white_clock.setText(
            f"White clock: {_format_live_lichess_clock(display.white_ms, white_precision, projected=False)}"
        )
        self._update_projected_lichess_clocks(
            game,
            clock_texts=(
                _format_live_lichess_clock(display.white_ms, white_precision, projected=True),
                _format_live_lichess_clock(display.black_ms, black_precision, projected=True),
            ),
        )

    def _browser_clock_values(
        self, game: LichessGameFull
    ) -> tuple[BrowserClocks | None, str]:
        reader = getattr(self, "_browser_clock_reader", None)
        if (
            reader is None
            or reader.game_id != game.game_id
            or getattr(self, "_lichess_game_id", None) != game.game_id
            or getattr(self, "_lichess_disconnect_requested", False)
            or _can_start_new_lichess_game(game.state)
        ):
            return None, "browser clocks unavailable"
        return reader.snapshot()

    def _update_projected_lichess_clocks(
        self,
        game: LichessGameFull | None,
        *,
        clock_texts: tuple[str, str] | None = None,
    ) -> None:
        timeout_result = (
            game is not None
            and game.state.status == "outoftime"
            and game.state.winner in ("white", "black")
        )
        terminal_result = (
            game is not None
            and game.state.result in ("1-0", "0-1", "1/2-1/2")
        )
        projection_available = (
            game is not None
            and self._calibration_result is not None
            and not self._board_orientation_needs_detection
            and not self._piece_side_orientation_needs_detection
        )
        if not projection_available or game is None:
            self._projector_window.set_edge_clocks(
                None,
                None,
                board_quarter_turns=self._board_quarter_turns,
            )
            return
        result = (
            cast(
                Literal["1-0", "0-1", "1/2-1/2"],
                game.state.result,
            )
            if terminal_result
            else None
        )
        if terminal_result and not self._lichess_clocks_available:
            self._projector_window.set_edge_clocks(
                None,
                None,
                board_quarter_turns=self._board_quarter_turns,
                result=result,
            )
            return
        clocks_visible = clock_texts is not None or (
            self._lichess_clocks_available
            and (
                self._lichess_clock_snapshot_monotonic is not None
                or terminal_result
            )
        )
        if not clocks_visible:
            self._projector_window.set_edge_clocks(
                None,
                None,
                board_quarter_turns=self._board_quarter_turns,
            )
            return
        white_time_ms, black_time_ms = _lichess_display_clock_times(
            game.state
        )
        white_clock, black_clock = clock_texts or (
            _format_projected_lichess_clock(white_time_ms),
            _format_projected_lichess_clock(black_time_ms),
        )
        expired_player: PlayerColor | None = None
        if timeout_result:
            expired_player = (
                "black" if game.state.winner == "white" else "white"
            )
        self._projector_window.set_edge_clocks(
            white_clock,
            black_clock,
            board_quarter_turns=self._board_quarter_turns,
            result=result,
            expired_player=expired_player,
            last_move=_projected_last_move(
                LegalGame.last_move_notation_from_history(game.initial_fen, game.state.moves),
                game.state.turn,
            ),
            illegal_player=CameraWindow._projected_illegal_move_player(self),
        )

    def _update_lichess_synchronization(
        self,
        game: LichessGameFull,
    ) -> None:
        self._latest_lichess_game = game
        CameraWindow._refresh_move_history(self)
        if (
            self._lichess_game_id != game.game_id
            or self._lichess_player_color is None
        ):
            self._lichess_sync_status.setText(
                "Lichess physical synchronization is waiting for account "
                "game metadata."
            )
            return
        if game.game_id != getattr(self, "_recognition_model_lichess_game", None):
            self._recognition_model_lichess_game = game.game_id
            CameraWindow._refresh_approved_board_model(self)
            CameraWindow._refresh_approved_obstruction_model(self)
        if game.game_id == getattr(self, "_lichess_resync_game_id", None):
            return
        self._cancel_offline_recovery_for_lichess()
        if (
            self._lichess_game_controller is None
            or self._lichess_game_controller.game_id != game.game_id
        ):
            initial_position = (
                LegalGame()
                if game.initial_fen == "startpos"
                else LegalGame(game.initial_fen)
            ).position
            current_game = LegalGame(game.state.fen)
            accepted_position = self._piece_synchronizer.position
            if (
                not self._reference_move_tracker.initialized
                or accepted_position
                not in (initial_position, current_game.position)
            ):
                self._lichess_sync_status.setText(
                    "Physical reconciliation required: compare the live "
                    "board with the current Lichess position."
                )
                self._record_runtime_diagnostic(
                    "lichess-reconciliation-required",
                    self._lichess_sync_status.text(),
                    include_images=True,
                )
                self._start_automatic_lichess_reconciliation()
                return
            self._lichess_game_controller = LichessGameController(
                game.game_id,
                game.initial_fen,
                self._lichess_player_color,
                self._lichess_opponent_name,
                physical_fen=(
                    current_game.fen
                    if accepted_position == current_game.position
                    else None
                ),
            )
        self._update_lichess_synchronization_state(game.state)

    def _update_lichess_synchronization_state(
        self,
        state: LichessGameState,
    ) -> None:
        resync_game_id = getattr(self, "_lichess_resync_game_id", None)
        if resync_game_id is not None and resync_game_id == self._lichess_game_id:
            return
        controller = self._lichess_game_controller
        if controller is None:
            return
        if (
            self._pending_lichess_local_uci is not None
            and state.moves in (
                controller.server_moves,
                (*controller.server_moves, self._pending_lichess_local_uci),
            )
        ):
            self._lichess_sync_status.setText(
                (
                    "Awaiting the Lichess submission response."
                    if state.moves == controller.server_moves
                    else "Lichess received the submitted move; awaiting the "
                    "submission response."
                )
            )
            return
        update = controller.accept_server_history(state.moves)
        self._lichess_sync_status.setText(update.message)
        self._record_runtime_diagnostic(
            "lichess-synchronization",
            update.message,
        )
        if update.state == "reconciliation-required":
            self._start_automatic_lichess_reconciliation()
            return
        signature = controller.expected_signature
        if signature is None:
            self._last_projected_lichess_uci = None
            return
        if signature.uci == self._last_projected_lichess_uci:
            return
        self._piece_status.setText(update.message)
        projected = self._project_lichess_move_guidance(
            (signature.source, signature.destination),
            ()
            if signature.kind == "castling"
            else tuple(
                change.square
                for change in signature.changes
                if change.square
                not in (signature.source, signature.destination)
            ),
        )
        self._last_projected_lichess_uci = (
            signature.uci if projected else None
        )

    def _record_runtime_diagnostic(
        self,
        event_type: str,
        message: str,
        *,
        details: dict[str, object] | None = None,
        tracker_update: ReferenceTrackerUpdate | None = None,
        include_images: bool = False,
        additional_images: dict[str, ImageArray] | None = None,
    ) -> None:
        controller = self._lichess_game_controller
        controller_state: dict[str, object] | None = None
        if controller is not None:
            controller_state = {
                "game_id": controller.game_id,
                "state": controller.state,
                "server_fen": controller.server_fen,
                "physical_fen": controller.physical_fen,
                "server_moves": list(controller.server_moves),
                "pending_moves": list(controller.pending_moves),
                "server_position": _diagnostic_position(
                    controller.server_position
                ),
                "controller_physical_position": _diagnostic_position(
                    controller.physical_position
                ),
            }
        tracker_state: dict[str, object] = {
            "initialized": self._reference_move_tracker.initialized,
            "last_state": self._last_runtime_tracker_state,
            "obstruction_indicator_active": (
                self._obstruction_indicator_active
            ),
            "obstruction": {
                "blocking": self._obstruction_blocking,
                "crossing": self._obstruction_detected,
            },
            "board_edge_indicator": {
                "active": self._board_edge_indicator_active,
                "active_seconds": (
                    None
                    if self._board_edge_indicator_active_since is None
                    else round(
                        max(
                            0.0,
                            monotonic()
                            - self._board_edge_indicator_active_since,
                        ),
                        3,
                    )
                ),
                "crossing_detected": (
                    self._board_edge_activity_detector.crossing_detected
                ),
                "largest_component_pixels": (
                    self._board_edge_activity_detector
                    .largest_component_pixels
                ),
                "largest_component_inside_pixels": (
                    self._board_edge_activity_detector
                    .largest_component_inside_pixels
                ),
                "largest_component_outside_pixels": (
                    self._board_edge_activity_detector
                    .largest_component_outside_pixels
                ),
                "largest_component_outer_halo_pixels": (
                    self._board_edge_activity_detector
                    .largest_component_outer_halo_pixels
                ),
                "largest_component_bounds": (
                    None
                    if (
                        self._board_edge_activity_detector
                        .largest_component_bounds
                        is None
                    )
                    else list(
                        self._board_edge_activity_detector
                        .largest_component_bounds
                    )
                ),
            },
            "detection_timing": self._detection_timing.snapshot(),
            "lichess_guidance": {
                "projection_active": (
                    self._lichess_guidance_projection_active
                ),
                "blackout_pending": self._lichess_guidance_blackout_pending,
                "reprojection_pending": (
                    self._lichess_guidance_reprojection_pending
                ),
                "generation": self._lichess_guidance_generation,
                "physical_squares": [
                    [row, column]
                    for row, column in self._lichess_guidance_squares
                ],
                "detector_manipulation_active": (
                    self._board_edge_indicator_active
                ),
                "lifecycle_state": (
                    "manipulating"
                    if self._board_edge_indicator_active
                    else "arming"
                ),
                "boundary_active": self._board_edge_indicator_active,
            },
            "illegal_correction": {
                "projection_active": (
                    self._illegal_correction_projection_active
                ),
                "blackout_pending": self._illegal_correction_blackout_pending,
                "generation": self._illegal_correction_generation,
                "physical_squares": [
                    [row, column]
                    for row, column
                    in self._illegal_correction_physical_squares
                ],
                "boundary_active": self._board_edge_indicator_active,
            },
        }
        if tracker_update is not None:
            tracker_state.update(
                {
                    "state": tracker_update.state,
                    "move": (
                        None
                        if tracker_update.move is None
                        else [
                            square_name(tracker_update.move[0]),
                            square_name(tracker_update.move[1]),
                        ]
                    ),
                    "message": tracker_update.message,
                    "decision_details": tracker_update.decision_details,
                }
            )
        active_camera: dict[str, object] | None = None
        if (
            self._camera is not None
            and 0 <= self._active_device_index < len(self._devices)
        ):
            active_device = self._devices[self._active_device_index]
            camera_format = self._camera.cameraFormat()
            camera_resolution = camera_format.resolution()
            active_camera = {
                "name": active_device.description(),
                "id": self._device_key(active_device),
                "width": camera_resolution.width(),
                "height": camera_resolution.height(),
                "maximum_fps": camera_format.maxFrameRate(),
            }
        selected_projector: dict[str, object] | None = None
        selected_projector_index = self._projector_selector.currentIndex()
        if 0 <= selected_projector_index < len(self._screens):
            selected_screen = self._screens[selected_projector_index]
            selected_geometry = selected_screen.geometry()
            selected_projector = {
                "name": selected_screen.name(),
                "manufacturer": selected_screen.manufacturer(),
                "model": selected_screen.model(),
                "width": selected_geometry.width(),
                "height": selected_geometry.height(),
                "x": selected_geometry.x(),
                "y": selected_geometry.y(),
            }
        calibration_metrics: dict[str, object] | None = None
        if self._calibration_result is not None:
            result = self._calibration_result
            calibration_metrics = {
                "calibration_mode": result.mode,
                "board_confidence": result.board_detection.confidence,
                "board_method": result.board_detection.method,
                "board_reprojection_error_pixels": (
                    result.board_detection.reprojection_error
                ),
                "mapping_coverage_ratio": result.mapping.coverage_ratio,
                "mapping_decoded_ratio": result.mapping.decoded_ratio,
                "mapping_inlier_ratio": result.mapping.inlier_ratio,
                "mapping_rms_error_projector_pixels": (
                    result.mapping.rms_error
                ),
                "mapping_maximum_error_projector_pixels": (
                    result.mapping.maximum_error
                ),
                "validation_rms_error_camera_pixels": (
                    None
                    if result.validation is None
                    else result.validation.rms_error
                ),
                "validation_maximum_error_camera_pixels": (
                    None
                    if result.validation is None
                    else result.validation.maximum_error
                ),
                "validation_maximum_square_fraction": (
                    None
                    if result.validation is None
                    else result.validation.maximum_square_fraction
                ),
            }
        state: dict[str, object] = {
            "application": {
                "python_version": sys.version,
                "platform": sys.platform,
                "opencv_version": cv2.__version__,
                "diagnostics_error": self._runtime_diagnostics_error,
            },
            "hardware": {
                "active_camera": active_camera,
                "available_cameras": [
                    {
                        "name": device.description(),
                        "id": self._device_key(device),
                    }
                    for device in self._devices
                ],
                "selected_projector": selected_projector,
                "available_projectors": [
                    {
                        "name": screen.name(),
                        "width": screen.geometry().width(),
                        "height": screen.geometry().height(),
                    }
                    for screen in self._screens
                ],
                "latest_frame_size": (
                    None
                    if self._latest_frame is None
                    else [
                        self._latest_frame.shape[1],
                        self._latest_frame.shape[0],
                    ]
                ),
                "camera_status": self._camera_status.text(),
            },
            "lichess": {
                "game_id": self._lichess_game_id,
                "player_color": self._lichess_player_color,
                "opponent": self._lichess_opponent_name,
                "connection_status": self._lichess_status.text(),
                "synchronization_status": self._lichess_sync_status.text(),
                "controller": controller_state,
                "display_position": _diagnostic_position(
                    self._lichess_board_widget.pieces
                ),
            },
            "physical": {
                "game_mode": self._game_mode,
                "accepted_position": _diagnostic_position(
                    self._piece_synchronizer.position
                ),
                "last_rejected_move": (
                    None
                    if self._last_rejected_move is None
                    else [
                        square_name(self._last_rejected_move[0]),
                        square_name(self._last_rejected_move[1]),
                    ]
                ),
                "reference_initialized": (
                    self._reference_move_tracker.initialized
                ),
                "diagnostic_images": {
                    "latest_camera": "diagnostics/runtime-camera.png",
                    "accepted_board": (
                        "diagnostics/runtime-accepted-board.png"
                    ),
                },
            },
            "tracker": tracker_state,
            "calibration": {
                "available": self._calibration_result is not None,
                "verified_available": (
                    self._verified_calibration_result is not None
                ),
                "camera_geometry_ready": self._camera_geometry_ready,
                "operation_active": self._calibrator.active,
                "quick_verification": self._calibrator.quick_verification,
                "validation_only": self._calibrator.validation_only,
                "coded_pattern_mode": self._calibrator.coded_pattern_mode,
                "adaptive_cropped_mode": (
                    self._calibrator.adaptive_cropped_mode
                ),
                "projector_output": self._alignment_monitor.output_mode,
                "metrics": calibration_metrics,
                "remembered_square": (
                    None
                    if self._remembered_board_square is None
                    else (
                        f"{chr(ord('a') + self._remembered_board_square[1])}"
                        f"{8 - self._remembered_board_square[0]}"
                    )
                ),
                "selected_square": (
                    None
                    if self._selected_board_square is None
                    else (
                        f"{chr(ord('a') + self._selected_board_square[1])}"
                        f"{8 - self._selected_board_square[0]}"
                    )
                ),
                "pending_square": (
                    None
                    if self._pending_board_square is None
                    else (
                        f"{chr(ord('a') + self._pending_board_square[1])}"
                        f"{8 - self._pending_board_square[0]}"
                    )
                ),
                "alignment_status": self._alignment_status.text(),
            },
            "ui": {
                "turn": self._turn_text.text(),
                "piece_status": self._piece_status.text(),
                "occupancy_status": self._occupancy_status.text(),
                "projector_status": self._projector_status.text(),
                "physical_board_enabled": self._board_widget.isEnabled(),
                "projector_window_visible": (
                    self._projector_window.isVisible()
                ),
                "board_images": {
                    "physical": "diagnostics/runtime-physical-ui.png",
                    "lichess": "diagnostics/runtime-lichess-ui.png",
                },
            },
        }
        images: dict[str, ImageArray] | None = None
        if include_images:
            images = {}
            if self._latest_frame is not None:
                images["camera"] = self._latest_frame
            accepted_reference = self._reference_move_tracker.reference
            if accepted_reference is not None:
                images["accepted-board"] = accepted_reference
        if additional_images:
            if images is None:
                images = {}
            images.update(additional_images)
        if include_images:
            if images is None:
                images = {}
            images.update(self._runtime_board_snapshot_images())
        try:
            queued = self._runtime_diagnostics.record_async(
                event_type,
                message,
                state,
                details=details,
                images=images,
            )
            writer_error = self._runtime_diagnostics.take_async_error()
            if writer_error is not None:
                raise OSError(writer_error)
            if not queued:
                raise OSError(
                    f"Runtime diagnostic event {event_type} was not queued."
                )
            self._runtime_diagnostics_error = None
        except (OSError, ValueError) as error:
            self._runtime_diagnostics_error = str(error)
            self._camera_status.setText(
                f"Runtime diagnostics unavailable: {error}"
            )

    def _runtime_board_snapshot_images(self) -> dict[str, ImageArray]:
        images: dict[str, ImageArray] = {}
        for name, widget in (
            ("physical-ui", self._board_widget),
            ("lichess-ui", self._lichess_board_widget),
        ):
            image = widget.grab().toImage().convertToFormat(
                QImage.Format.Format_RGB888
            )
            width = image.width()
            height = image.height()
            bytes_per_line = image.bytesPerLine()
            buffer = np.frombuffer(
                image.bits(),
                dtype=np.uint8,
                count=image.sizeInBytes(),
            ).reshape(height, bytes_per_line)
            rgb = buffer[:, : width * 3].reshape(height, width, 3)
            images[name] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return images

    def _lichess_thread_finished(self) -> None:
        self._lichess_thread = None
        self._lichess_worker = None
        self._lichess_client = None
        self._lichess_connection_button.setText("Connect")
        self._lichess_connection_button.setEnabled(True)
        self._start_new_lichess_game_button.setEnabled(
            _can_start_new_lichess_game(self._latest_lichess_state)
        )
        self._update_lichess_game_control_buttons()
        if self._lichess_disconnect_requested:
            self._lichess_status.setText("Lichess disconnected.")
        self._lichess_disconnect_requested = False
        if self._close_pending:
            QTimer.singleShot(0, self.close)

    def _lichess_submission_finished(self) -> None:
        self._lichess_submission_thread = None
        self._lichess_submission_worker = None
        if self._close_pending:
            QTimer.singleShot(0, self.close)

    def _lichess_game_action_finished(self) -> None:
        self._lichess_game_action_thread = None
        self._lichess_game_action_worker = None
        self._update_lichess_game_control_buttons()
        if self._close_pending:
            QTimer.singleShot(0, self.close)

    def _update_turn_indicator(self) -> None:
        CameraWindow._refresh_move_history(self)
        lichess_controller = getattr(
            self,
            "_lichess_game_controller",
            None,
        )
        lichess_physical_turn = (
            None
            if lichess_controller is None
            else lichess_controller.physical_turn
        )
        undo_button = getattr(self, "_undo_last_move_button", None)
        if undo_button is not None:
            undo_button.setVisible(
                self._game_mode == "offline-game"
                and lichess_controller is None
                and self._latest_lichess_state is None
            )
            undo_button.setEnabled(CameraWindow._can_undo_offline_move(self))
        state = (
            _lichess_turn_indicator_state(
                self._latest_lichess_state,
                lichess_physical_turn,
            )
            if self._latest_lichess_state is not None
            else None
            if getattr(self, "_offline_turn_inference_pending", False)
            else _turn_indicator_state(self._game_mode, self._legal_game)
        )
        if state is None:
            self._turn_indicator.hide()
            self._turn_text.setText("Not enforced")
            self._turn_indicator.setToolTip("")
            self._turn_indicator.setAccessibleName("No enforced chess turn")
            self._update_projected_turn_indicator()
            return
        color, description = state
        self._turn_indicator.setStyleSheet(
            f"background-color: {color}; border: 2px solid #404040;"
        )
        self._turn_indicator.setToolTip(description)
        self._turn_indicator.setAccessibleName(description)
        self._turn_indicator.show()
        self._turn_text.setText(description)
        self._update_projected_turn_indicator()

    def _refresh_move_history(self) -> None:
        history_widget = getattr(self, "_move_history", None)
        if history_widget is None:
            return
        lichess_game = getattr(self, "_latest_lichess_game", None)
        if (
            lichess_game is not None
            and lichess_game.game_id == getattr(self, "_lichess_game_id", None)
        ):
            try:
                history = LegalGame.san_history_from_history(
                    lichess_game.initial_fen,
                    lichess_game.state.moves,
                )
            except ValueError as error:
                text = f"Move history unavailable: {error}"
            else:
                text = _format_san_move_history(
                    history,
                    continuous=CameraWindow._move_history_is_continuous(self),
                )
        elif getattr(self, "_game_mode", "diagnostic") == "offline-game":
            text = _format_san_move_history(
                self._legal_game.san_history,
                continuous=CameraWindow._move_history_is_continuous(self),
            )
        else:
            text = ""
        display = text or "No moves recorded."
        if history_widget.toPlainText() == display:
            return
        history_widget.setPlainText(display)
        scrollbar = history_widget.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _move_history_is_continuous(self) -> bool:
        toggle = getattr(self, "_move_history_continuous", None)
        return toggle is not None and toggle.isChecked()

    def _move_history_layout_changed(self, continuous: bool) -> None:
        self._settings.setValue(
            _MOVE_HISTORY_CONTINUOUS_SETTING,
            continuous,
        )
        self._settings.sync()
        CameraWindow._refresh_move_history(self)

    def _fit_physical_board_width(self) -> None:
        board = getattr(self, "_board_widget", None)
        if board is None:
            return
        square_size = max(board.minimumWidth(), board.height())
        if board.width() != square_size:
            board.setFixedWidth(square_size)

    def _update_projected_turn_indicator(self) -> None:
        lichess_controller = getattr(
            self,
            "_lichess_game_controller",
            None,
        )
        player = (
            None
            if (
                getattr(self, "_offline_turn_inference_pending", False)
                and self._latest_lichess_state is None
            )
            else _projected_turn_player(
                self._project_turn_indicator,
                self._game_mode,
                self._legal_game,
                self._latest_lichess_state,
                (
                    None
                    if lichess_controller is None
                    else lichess_controller.physical_turn
                ),
            )
        )
        self._projector_window.set_turn_indicator(
            player, board_quarter_turns=self._board_quarter_turns,
        )
        if self._latest_lichess_state is not None:
            return
        if (
            getattr(self, "_offline_clock_enabled", False)
            and self._game_mode == "offline-game"
        ):
            self._refresh_offline_clock_display()
            return
        offline_result = (
            self._legal_game.status.result
            if (
                self._game_mode == "offline-game"
                and self._legal_game.status.result
                in ("1-0", "0-1", "1/2-1/2")
            )
            else None
        )
        self._projector_window.set_edge_clocks(
            None,
            None,
            board_quarter_turns=self._board_quarter_turns,
            result=cast(
                Literal["1-0", "0-1", "1/2-1/2"] | None,
                offline_result,
            ),
        )

    def _restore_move_reference(self) -> None:
        if (
            (
                getattr(self, "_offline_camera_paused", False)
                and self._lichess_game_controller is None
            )
            or self._camera is None
            or not self._piece_synchronizer.initialized
            or not 0 <= self._active_device_index < len(self._devices)
        ):
            return
        resolution = self._camera.cameraFormat().resolution()
        try:
            reference = self._reference_store.load_matching(
                camera_id=self._device_key(
                    self._devices[self._active_device_index]
                ),
                camera_resolution=(
                    resolution.width(),
                    resolution.height(),
                ),
                orientation=self._board_quarter_turns,
                position=self._piece_synchronizer.position,
            )
        except ValueError as error:
            self._piece_status.setText(str(error))
            return
        if reference is None:
            return
        self._reference_move_tracker.set_canonical_reference(reference)
        self._piece_status.setText(
            "Piece position and move reference restored."
        )

    def _persist_move_reference(self) -> None:
        reference = self._reference_move_tracker.reference
        if (
            reference is None
            or self._camera is None
            or not self._piece_synchronizer.initialized
            or not 0 <= self._active_device_index < len(self._devices)
        ):
            return
        resolution = self._camera.cameraFormat().resolution()
        try:
            self._reference_store.save(
                reference,
                camera_id=self._device_key(
                    self._devices[self._active_device_index]
                ),
                camera_resolution=(
                    resolution.width(),
                    resolution.height(),
                ),
                orientation=self._board_quarter_turns,
                position=self._piece_synchronizer.position,
            )
        except OSError as error:
            self._piece_status.setText(str(error))

    def _detect_current_board_orientation(self) -> None:
        if (
            not self._board_orientation_needs_detection
            or self._latest_frame is None
            or self._calibration_result is None
        ):
            return
        try:
            detected_turns = detect_board_orientation(
                bgr_to_gray(self._latest_frame),
                self._calibration_result.mapping.camera_grid,
            )
        except (CalibrationError, ValueError):
            return
        complete_orientation_retained = (
            self._board_quarter_turns % 2
            == detected_turns % 2
        )
        if not complete_orientation_retained:
            self._board_quarter_turns = detected_turns
        self._board_orientation_needs_detection = False
        if not complete_orientation_retained:
            self._update_projected_turn_indicator()
        if (
            complete_orientation_retained
            and self._piece_side_orientation_needs_detection
            and self._piece_synchronizer.position != LegalGame().position
        ):
            self._piece_side_orientation_needs_detection = False
            self._refresh_pending_lichess_guidance()

    def _set_piece_recording_orientation(self, turns: int) -> None:
        if turns not in (0, 1, 2, 3):
            raise ValueError("Board orientation must be a quarter-turn count.")
        if self._latest_frame is None or self._calibration_result is None:
            raise ValueError(
                "A verified live camera frame is required for orientation."
            )
        self._board_quarter_turns = turns
        self._board_orientation_needs_detection = False
        self._piece_side_orientation_needs_detection = False
        self._settings.setValue(_BOARD_ORIENTATION_SETTING, turns)
        self._settings.sync()
        if self._settings.status() != QSettings.Status.NoError:
            raise OSError("Could not persist the board orientation.")
        self._reference_move_tracker.set_reference(
            self._latest_frame,
            self._calibration_result.mapping.camera_grid,
            turns,
        )
        self._persist_move_reference()
        self._refresh_pending_lichess_guidance()

    def _restore_remembered_square(self) -> None:
        if (
            self._remembered_board_square is None
            or self._calibration_result is None
            or self._calibrator.active
        ):
            return
        row, column = self._remembered_board_square
        if not self._open_projector():
            return
        self._selected_board_square = None
        self._pending_board_square = (row, column)
        self._board_widget.set_selected_square((row, column))
        self._projector_status.setText(
            "Restoring the remembered square after capturing a black reference."
        )
        QTimer.singleShot(
            250,
            lambda: self._project_board_square_after_black(row, column),
        )

    def _calibration_error(self, source: str, message: str) -> None:
        self._projector_window.show_black()
        invalidation_error = self._invalidate_saved_calibration()
        self._invalidate_calibration()
        camera_state = "error" if source == "camera" else "ok"
        projector_state = "error" if source == "projector" else "ok"
        self._set_calibration_indicator(
            self._camera_calibration_indicator,
            "Camera calibration",
            camera_state,
            message if source == "camera" else "",
        )
        self._set_calibration_indicator(
            self._projector_calibration_indicator,
            "Projector calibration",
            projector_state,
            message if source == "projector" else "",
        )
        self._alignment_status.setText(
            f"{source.capitalize()} calibration error: {message} "
            "The projection mapping was invalidated."
        )
        self._projector_status.setText(
            "Projection unavailable until calibration succeeds."
        )
        if invalidation_error is not None:
            self._projector_status.setText(
                f"{self._projector_status.text()} {invalidation_error}"
            )
        self._record_runtime_diagnostic(
            "alignment-calibration-error",
            message,
            details={
                "source": source,
                "previous_calibration_retained": False,
                "previous_calibration_invalidated": True,
            },
            include_images=True,
        )

    def _invalidate_saved_calibration(self) -> str | None:
        try:
            self._calibration_store.invalidate()
        except OSError as error:
            return str(error)
        return None

    def _projector_selection_changed(self) -> None:
        if self._calibrator.active:
            return
        selected_index = self._projector_selector.currentIndex()
        if 0 <= selected_index < len(self._screens):
            selected_screen = self._screens[selected_index]
            self._settings.setValue(
                _PROJECTOR_SETTING,
                selected_screen.name(),
            )
            self._settings.setValue(
                _PROJECTOR_LABEL_SETTING,
                CameraWindow._projector_screen_label(
                    selected_screen,
                    QGuiApplication.primaryScreen(),
                ),
            )
            self._settings.sync()
        self._record_runtime_diagnostic(
            "projector-selection-changed",
            "The selected projector display changed.",
            details={
                "selected_index": self._projector_selector.currentIndex()
            },
        )
        CameraWindow._restore_saved_calibration(self)

    def _restore_saved_calibration(self) -> None:
        if self._camera is None:
            return
        CameraWindow._close_focus_dialog(self)
        selected_index = self._projector_selector.currentIndex()
        if not 0 <= selected_index < len(self._screens):
            self._invalidate_calibration()
            self._projector_status.setText(
                "No projector display is selected; the saved calibration "
                "waits for the projector."
            )
            self._record_runtime_diagnostic(
                "saved-calibration-unavailable",
                "No projector display is selected.",
                details={"reason": "projector-unavailable"},
            )
            return

        active_device = self._devices[self._active_device_index]
        camera_resolution = self._camera.cameraFormat().resolution()
        selected_screen = self._screens[selected_index]
        projector_geometry = selected_screen.geometry()
        try:
            saved = self._calibration_store.load_for_projector(
                camera_id=self._device_key(active_device),
                camera_resolution=(
                    camera_resolution.width(),
                    camera_resolution.height(),
                ),
                projector_name=selected_screen.name(),
                projector_resolution=(
                    projector_geometry.width(),
                    projector_geometry.height(),
                ),
            )
        except (OSError, ValueError) as error:
            self._record_runtime_diagnostic(
                "saved-calibration-load-failed",
                str(error),
            )
            saved = None
        self._invalidate_calibration()
        if self._open_projector():
            seed = saved.result if saved is not None and saved.camera_matches else None
            self._continuous_calibration.start(
                (projector_geometry.width(), projector_geometry.height()), seed,
            )
            self._record_runtime_diagnostic(
                "continuous-calibration-started",
                self._projector_status.text(),
                details={"saved_seed": seed is not None},
            )

    def _warn_camera_framing(
        self,
        frame_shape: tuple[int, int],
        camera_grid: FloatArray,
    ) -> None:
        message, visible_squares = _camera_framing_report(
            frame_shape,
            camera_grid,
        )
        if message is None:
            return
        self._projector_status.setText(
            f"{self._projector_status.text()} {message}"
        )
        self._record_runtime_diagnostic(
            "camera-framing-short",
            message,
            details={"visible_band_squares": visible_squares},
        )
        previous = self._camera_framing_dialog
        if previous is not None:
            previous.close()
        dialog = _silent_message_box(self, "Camera framing", message)
        dialog.setStandardButtons(QMessageBox.StandardButton.Ok)
        dialog.setModal(False)
        self._camera_framing_dialog = dialog
        dialog.show()

    def _close_focus_dialog(self) -> None:
        dialog = self._focus_dialog
        self._focus_dialog = None
        self._focus_guide_grid = None
        if dialog is not None:
            dialog.close()

    def _begin_focus_and_point(self, *, crop_to_saved: bool = True) -> None:
        if not self._open_projector():
            return
        CameraWindow._close_focus_dialog(self)
        selected_screen = self._screens[self._projector_selector.currentIndex()]
        geometry = selected_screen.geometry()
        saved = None
        if crop_to_saved and self._latest_frame is not None:
            camera_height, camera_width = self._latest_frame.shape[:2]
            active_device = self._devices[self._active_device_index]
            try:
                saved = self._calibration_store.load_for_projector(
                    camera_id=self._device_key(active_device),
                    camera_resolution=(camera_width, camera_height),
                    projector_name=selected_screen.name(),
                    projector_resolution=(geometry.width(), geometry.height()),
                )
            except OSError:
                saved = None
        if saved is None:
            pattern = focus_pattern(geometry.width(), geometry.height())
        else:
            pattern = board_focus_pattern(
                geometry.width(),
                geometry.height(),
                saved.result.mapping.projector_grid,
            )
            if saved.camera_matches:
                self._focus_guide_grid = saved.result.mapping.camera_grid
        self._suspend_selected_square()
        self._alignment_monitor.set_paused("focus pattern")
        self._projector_window.show_pattern(pattern)
        self._projector_status.setText(
            "Focus and point the camera, then click OK."
        )
        guide = (
            " Aim the camera until the board fills the inner green outline in "
            "the camera view. The outer outline marks the area around the "
            "board that the camera must also see; when it is red, move the "
            "camera back or zoom out, then recalibrate."
            if self._focus_guide_grid is not None
            else ""
        )
        dialog = _silent_message_box(
            self,
            "Focus and point the camera",
            "Focus the camera and the projector on the pattern, and point "
            f"the camera at the whole board.{guide} Click OK when done.",
        )
        dialog.setStandardButtons(QMessageBox.StandardButton.Ok)
        dialog.setModal(False)
        dialog.finished.connect(
            lambda _result, shown=dialog: CameraWindow._finish_focus_and_point(
                self,
                shown,
            )
        )
        self._focus_dialog = dialog
        self._record_runtime_diagnostic(
            "focus-and-point-shown",
            self._projector_status.text(),
            details={
                "crop_to_saved": crop_to_saved,
                "saved_board_area": saved is not None,
                "camera_guide": self._focus_guide_grid is not None,
            },
        )
        dialog.show()

    def _finish_focus_and_point(self, dialog: QMessageBox) -> None:
        if dialog is not self._focus_dialog:
            return
        self._focus_dialog = None
        self._focus_guide_grid = None
        self._projector_window.show_black()
        self._alignment_monitor.set_black()
        self._restore_remembered_square()
        self._projector_status.setText(
            "Focus pattern closed; projector returned to black."
            if self._calibration_result is not None
            else f"Focus pattern closed. {_NOT_CALIBRATED_STATUS}"
        )

    def _show_calibration_support_map(self) -> bool:
        pattern = self._calibrator.support_map
        if pattern is None:
            return False
        self._projector_window.show_pattern(pattern)
        return True

    def _show_camera_clearance_view(self) -> bool:
        image = self._calibrator.camera_clearance_view
        if image is None:
            return False
        self._snapshot_visible = True
        self._clearance_view_visible = True
        self._snapshot_button.setEnabled(False)
        self._resume_button.setEnabled(True)
        self._detection_status.setText(_CALIBRATION_CLEAR_ACTION)
        self._display_frame(image)
        return True

    def _calibration_failure_action(self, map_shown: bool) -> str:
        kind = self._calibrator.failure_kind
        if not map_shown and CameraWindow._show_camera_clearance_view(self):
            action = _CALIBRATION_CLEAR_ACTION
        elif map_shown and (
            kind == FAILURE_CLEAR_PIECES or self._calibrator.clearance_squares
        ):
            action = _CALIBRATION_CLEAR_MAP_ACTION
        else:
            action = _CALIBRATION_FAILURE_INSTRUCTIONS.get(
                kind,
                _CALIBRATION_FAILURE_INSTRUCTIONS[FAILURE_UNRELIABLE],
            )
            if map_shown:
                action = f"Green squares were usable for calibration. {action}"
        attempts = self._calibrator.adaptive_attempt
        if attempts > 1:
            action = f"Calibration failed after {attempts} attempts. {action}"
        return action

    def _show_calibration_failure_dialog(
        self,
        title: str,
        message: str,
        action: str,
    ) -> None:
        _show_message(self, title, f"{action}\n\nDetails: {message}")

    def _projector_calibration_attempt_failed(self, message: str) -> None:
        self._record_runtime_diagnostic(
            "calibration-attempt-failed",
            message,
            details=dict(self._calibrator.diagnostic_details),
            include_images=True,
            additional_images={
                f"calibration-{name}": image
                for name, image in self._calibrator.diagnostic_captures.items()
            },
        )

    def _alignment_recovery_projection_requested(
        self,
        pattern: ImageArray,
        message: str,
        details: dict[str, object],
    ) -> None:
        if (
            self._calibration_result is None
            or getattr(self, "_exclusive_board_diagnostic_active", False)
        ):
            return
        self._suspend_selected_square()
        if not self._projector_window.isVisible():
            # Opening resets the monitor to black, so recovery is requested
            # again with a black reference taken from the open projector.
            self._open_projector()
            return
        self._projector_window.set_calibration_overlays_suppressed(True)
        try:
            self._projector_window.show_pattern(pattern)
        except (RuntimeError, ValueError) as error:
            self._record_runtime_diagnostic(
                "alignment-recovery-projection-failed",
                str(error),
                details=details,
                include_images=True,
            )
            return
        self._alignment_monitor.recovery_projection_shown()
        if not details.get("announce"):
            return
        stage = details.get("stage")
        self._projector_status.setText(message)
        self._record_runtime_diagnostic(
            "alignment-recovery-refining"
            if stage == "fringe"
            else (
                "alignment-recovery-verifying"
                if stage == "verify"
                else "alignment-recovery-started"
            ),
            message,
            details=details,
            include_images=True,
        )

    def _alignment_recovery_completed(
        self,
        result: CalibrationResult,
        message: str,
        details: dict[str, object],
        images: dict[str, ImageArray],
    ) -> None:
        self._projector_window.show_black()
        self._projector_window.set_calibration_overlays_suppressed(False)
        self._activate_calibration_result(result, projector_alignment_verified=True)
        mapping_changed = details["mapping_changed"]
        save_error: str | None = None
        saved_name: str | None = None
        backup_name: str | None = None
        selected_index = self._projector_selector.currentIndex()
        if not mapping_changed:
            self._projector_status.setText(message)
        elif (
            0 <= selected_index < len(self._screens)
            and self._latest_frame is not None
        ):
            selected_screen = self._screens[selected_index]
            active_device = self._devices[self._active_device_index]
            camera_height, camera_width = self._latest_frame.shape[:2]
            projector_geometry = selected_screen.geometry()
            try:
                backup_path = self._calibration_store.backup(
                    "before-recovery"
                )
                backup_name = (
                    None if backup_path is None else backup_path.name
                )
                saved_path = self._calibration_store.save(
                    result,
                    camera_name=active_device.description(),
                    camera_id=self._device_key(active_device),
                    camera_resolution=(camera_width, camera_height),
                    projector_name=selected_screen.name(),
                    projector_resolution=(
                        projector_geometry.width(),
                        projector_geometry.height(),
                    ),
                )
            except OSError as error:
                save_error = str(error)
            else:
                saved_name = saved_path.name
        else:
            save_error = "No camera frame or projector is available."
        if mapping_changed:
            self._projector_status.setText(
                f"{message} Saved to calibrations/{saved_name}."
                if save_error is None
                else f"{message} Saving the recovered calibration failed: "
                f"{save_error}"
            )
        if self._latest_frame is not None:
            CameraWindow._warn_camera_framing(
                self,
                self._latest_frame.shape[:2],
                result.mapping.camera_grid,
            )
        selected = details.get("selected")
        hypothesis = (
            selected.get("hypothesis") if isinstance(selected, dict) else None
        )
        if (
            mapping_changed
            and details.get("reason") != "startup-projector-check"
            and not details.get("measurement_only")
        ):
            self._set_calibration_indicator(
                self._camera_calibration_indicator,
                "Camera calibration (recovered: "
                + (
                    "re-measured"
                    if details.get("refined")
                    else (
                        "board moved"
                        if hypothesis == "board_moved"
                        else "camera moved"
                    )
                )
                + ")",
                "ok",
                self._projector_status.text(),
            )
        self._record_runtime_diagnostic(
            "alignment-recovery-completed",
            self._projector_status.text(),
            details={
                **details,
                "save_error": save_error,
                "previous_calibration_backup": backup_name,
            },
            include_images=True,
            additional_images=images,
        )

    def _alignment_recovery_failed(
        self,
        message: str,
        details: dict[str, object],
        images: dict[str, ImageArray],
    ) -> None:
        self._projector_window.show_black()
        self._projector_window.set_calibration_overlays_suppressed(False)
        fallback_mapping = (
            None
            if getattr(self, "_calibration_result", None) is None
            else self._calibration_result.mapping
        )
        self._invalidate_calibration()
        self._calibration_fallback_mapping = fallback_mapping
        if details.get("reason") == "startup-projector-check":
            self._set_calibration_indicator(
                self._projector_calibration_indicator,
                "Projector calibration",
                "error",
                message,
            )
        else:
            self._set_calibration_indicator(
                self._camera_calibration_indicator,
                "Camera calibration",
                "error",
                message,
            )
        self._projector_status.setText(
            f"Automatic alignment recovery failed: {message} The saved "
            "calibration was kept; start a calibration to continue."
        )
        self._record_runtime_diagnostic(
            "alignment-recovery-failed",
            self._projector_status.text(),
            details=details,
            include_images=True,
            additional_images=images,
        )

    def _stop_continuous_calibration(self) -> None:
        trial = getattr(self, "_continuous_calibration", None)
        if trial is not None:
            trial.stop()
            self._projector_window.set_alignment_output(None, None)

    def _occupied_calibration_squares(self) -> frozenset[tuple[int, int]]:
        if self._piece_side_orientation_needs_detection:
            return frozenset()
        return frozenset(
            self._physical_board_square(row, col)
            for row, col in self._piece_synchronizer.position
        )

    def _continuous_calibration_output(
        self, pattern: ImageArray | None, grid: FloatArray | None,
    ) -> None:
        self._projector_window.set_alignment_output(
            pattern, grid, exclusive=not self._projector_alignment_verified,
        )

    def _continuous_calibration_suspended(self, message: str) -> None:
        self._camera_geometry_ready = False
        self._projector_alignment_verified = False
        self._projector_validation_live = False
        self._projector_window.set_alignment_output(None, None, exclusive=True)
        self._projector_window.show_black()
        self._suspend_selected_square()
        self._projector_status.setText(f"Automatic alignment suspended: {message}")
        self._refresh_calibration_indicators()
        measurement = self._continuous_calibration.measurement_frame
        self._record_runtime_diagnostic(
            "continuous-calibration-suspended", message, include_images=True,
            additional_images=None if measurement is None else {"calibration-measurement": measurement},
        )

    def _continuous_calibration_accepted(
        self, result: CalibrationResult, establishing: bool,
    ) -> None:
        if establishing:
            self._projector_window.show_black()
            self._activate_calibration_result(result, projector_alignment_verified=True)
        else:
            previous = self._calibration_result
            displacement = 0.0 if previous is None else float(np.max(
                np.linalg.norm(
                    result.mapping.camera_grid - previous.mapping.camera_grid, axis=2,
                )
            ))
            self._apply_alignment_mapping_update(result.mapping, displacement)
            self._calibration_result = result
            self._verified_calibration_result = result
        self._projector_window.set_alignment_output(None, result.mapping.projector_grid)
        self._projector_status.setText("Automatic projector alignment verified.")
        if establishing and self._latest_frame is not None:
            screen = self._screens[self._projector_selector.currentIndex()]
            device = self._devices[self._active_device_index]
            geometry = screen.geometry()
            height, width = self._latest_frame.shape[:2]
            try:
                self._calibration_store.backup("before-continuous-calibration")
                self._calibration_store.save(
                    result,
                    camera_name=device.description(),
                    camera_id=self._device_key(device),
                    camera_resolution=(width, height),
                    projector_name=screen.name(),
                    projector_resolution=(geometry.width(), geometry.height()),
                )
            except OSError as error:
                self._projector_status.setText(
                    f"Automatic alignment verified, but could not save: {error}"
                )
        self._record_runtime_diagnostic(
            "continuous-calibration-verified",
            self._projector_status.text(),
            details={
                "startup_or_reacquisition": establishing,
                "maximum_square_fraction": (
                    None if result.validation is None
                    else result.validation.maximum_square_fraction
                ),
            },
        )

    def _receive_video_frame(self, video_frame: QVideoFrame) -> None:
        if not video_frame.isValid():
            return

        image = video_frame.toImage()
        if image.isNull():
            self._detection_status.setText(
                "The selected camera produced an unreadable video frame."
            )
            return

        rgb_image = image.convertToFormat(QImage.Format.Format_RGB888)
        width = rgb_image.width()
        height = rgb_image.height()
        bytes_per_line = rgb_image.bytesPerLine()
        buffer = np.frombuffer(
            rgb_image.bits(),
            dtype=np.uint8,
            count=rgb_image.sizeInBytes(),
        ).reshape(height, bytes_per_line)
        rgb_frame = buffer[:, : width * 3].reshape(height, width, 3)
        camera_frame: ImageArray = np.asarray(
            cv2.cvtColor(
                rgb_frame,
                cv2.COLOR_RGB2BGR,
            ),
            dtype=np.uint8,
        )
        self._latest_frame = camera_frame.copy()
        self._alignment_monitor.accept_frame(self._latest_frame)
        self._calibrator.accept_frame(camera_frame)
        trial = getattr(self, "_continuous_calibration", None)
        if (
            trial is not None
            and self._projector_window.isVisible()
            and not self._calibrator.active
            and not self._exclusive_board_diagnostic_active
            and self._projector_window.output_mode != "pattern"
        ):
            trial.accept_frame(camera_frame)
        self._camera_frame_sequence += 1
        self._fresh_frame_dispatcher.offer(self._camera_frame_sequence)
        if self._snapshot_visible:
            return
        if not CameraWindow._live_preview_wanted(self):
            if self._current_pixmap is not None:
                CameraWindow._show_live_preview_off(self)
            return

    def _process_fresh_camera_frame(self, _sequence: int) -> None:
        self._timed_occupancy_tick()

    def _fresh_frame_start_interval_milliseconds(self) -> int:
        trial = getattr(self, "_continuous_calibration", None)
        gameplay_ready = trial is None or trial.gameplay_ready
        gameplay_active = (
            self._game_mode == "offline-game"
            or self._lichess_game_controller is not None
        )
        fast_obstruction = (
            self._obstruction_ai is not None
            and self._obstruction_blocking
            and gameplay_active
        )
        tracker = getattr(self, "_reference_move_tracker", None)
        fast_offline_confirmation = (
            self._game_mode == "offline-game"
            and getattr(tracker, "last_state", None)
            in ("settling", "candidate")
        )
        fast_gameplay = (
            gameplay_ready
            and self._calibration_result is not None
            and self._camera_geometry_ready
            and self._alignment_monitor.output_mode == "black"
            and not self._calibrator.active
            and not self._exclusive_board_diagnostic_active
            and (fast_obstruction or fast_offline_confirmation)
        )
        return (
            _BLOCKED_OBSTRUCTION_FRAME_INTERVAL_MILLISECONDS
            if fast_gameplay
            else _GAMEPLAY_FRAME_INTERVAL_MILLISECONDS
        )

    def _schedule_fresh_frame(
        self,
        delay_milliseconds: int,
        callback: Callable[[], None],
    ) -> None:
        if self._fresh_frame_callback is not None:
            raise RuntimeError("Fresh-frame recognition is already scheduled.")
        self._fresh_frame_callback = callback
        self._fresh_frame_timer.start(delay_milliseconds)

    def _run_scheduled_fresh_frame(self) -> None:
        callback = self._fresh_frame_callback
        self._fresh_frame_callback = None
        if callback is not None:
            callback()

    def _record_fresh_frame_timing(self, timing: _FreshFrameTiming) -> None:
        self._live_gameplay_telemetry.scheduler_observation(
            sequence=timing.sequence,
            frame_age_seconds=timing.frame_age_seconds,
            start_interval_seconds=timing.start_interval_seconds,
            processing_seconds=timing.processing_seconds,
            coalesced_frames=timing.coalesced_frames,
        )

    def _refresh_live_preview(self) -> None:
        if (
            self._snapshot_visible
            or self._latest_frame is None
            or not CameraWindow._live_preview_wanted(self)
        ):
            return
        guide_grid = CameraWindow._camera_guide_grid(self)
        frame = self._latest_frame
        self._display_frame(
            frame
            if guide_grid is None
            else _draw_board_guide(frame, guide_grid)
        )
        self._detection_status.setText(
            "Live preview. Take a snapshot to detect the board."
        )

    def _take_snapshot(self) -> None:
        if self._latest_frame is None:
            self._detection_status.setText(
                "No camera frame is available for a snapshot."
            )
            return

        snapshot = self._latest_frame.copy()
        detection = _snapshot_board_detection(
            self._detector,
            snapshot,
            self._calibration_result,
        )
        overlay: ImageArray | None = None
        if detection is not None:
            overlay = self._detector.draw_overlay(
                snapshot,
                detection,
            )
            snapshot = overlay
            fit_text = (
                f", fit error {detection.reprojection_error:.2f} px"
                if detection.reprojection_error is not None
                else ""
            )
            self._detection_status.setText(
                f"Board detected - confidence "
                f"{detection.confidence:.0%}, "
                f"method {detection.method}{fit_text}"
            )
        else:
            self._detection_status.setText(
                "No complete empty 8x8 board was detected in this snapshot."
            )
        self._record_runtime_diagnostic(
            "board-snapshot-detected" if detection is not None else (
                "board-snapshot-detection-failed"
            ),
            self._detection_status.text(),
            details={
                "confidence": (
                    None if detection is None else detection.confidence
                ),
                "method": None if detection is None else detection.method,
                "reprojection_error_pixels": (
                    None
                    if detection is None
                    else detection.reprojection_error
                ),
            },
            include_images=True,
        )

        if self._save_diagnostics.isChecked():
            active_device = self._devices[self._active_device_index]
            try:
                capture_directory = self._diagnostic_store.save(
                    original=self._latest_frame,
                    overlay=overlay,
                    detection=detection,
                    camera_name=active_device.description(),
                    camera_id=self._device_key(active_device),
                )
            except OSError as error:
                _show_message(self, "Diagnostic save failed", str(error))
                self._detection_status.setText(
                    f"{self._detection_status.text()} Diagnostic save failed."
                )
            else:
                self._detection_status.setText(
                    f"{self._detection_status.text()} "
                    f"Saved to diagnostics/{capture_directory.name}."
                )

        self._snapshot_visible = True
        self._snapshot_button.setEnabled(False)
        self._resume_button.setEnabled(True)
        self._display_frame(snapshot)

    def _capture_raw_camera_frame(self) -> None:
        if self._latest_frame is None:
            self._camera_status.setText(
                "No camera frame is available for a raw capture."
            )
            return

        active_device = self._devices[self._active_device_index]
        try:
            capture_directory = self._raw_camera_capture.capture(
                self._latest_frame,
                camera_name=active_device.description(),
                camera_id=self._device_key(active_device),
            )
        except OSError as error:
            self._camera_status.setText(
                f"Raw camera capture failed: {error}"
            )
            _show_message(self, "Diagnostic capture failed", str(error))
            return

        self._camera_status.setText(
            "Raw camera frame saved to "
            f"diagnostics/{capture_directory.name}."
        )

    def _resume_live_camera(self) -> None:
        self._snapshot_visible = False
        self._clearance_view_visible = False
        self._snapshot_button.setEnabled(not self._calibrator.active)
        self._resume_button.setEnabled(False)
        CameraWindow._refresh_top_pane(self)
        if not CameraWindow._live_preview_wanted(self):
            CameraWindow._show_live_preview_off(self)
            return
        self._detection_status.setText(
            "Live preview. Take a snapshot to detect the board."
        )
        if self._latest_frame is not None:
            self._display_frame(self._latest_frame)

    def _display_frame(self, frame: ImageArray) -> None:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb_frame.shape
        image = QImage(
            rgb_frame.data,
            width,
            height,
            channels * width,
            QImage.Format.Format_RGB888,
        ).copy()
        self._current_pixmap = QPixmap.fromImage(image)
        self._update_preview()

    def _update_preview(self) -> None:
        if self._current_pixmap is None:
            return
        self._preview.setPixmap(
            self._current_pixmap.scaled(
                self._preview.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def resizeEvent(self, event: QResizeEvent) -> None:
        self._update_preview()
        super().resizeEvent(event)
        QTimer.singleShot(0, self._fit_physical_board_width)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Q):
            self.close()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:
        if (
            self._lichess_ai_creation_thread is not None
            and self._lichess_ai_creation_thread.isRunning()
        ):
            self._close_pending = True
            self._lichess_status.setText(
                "Waiting for Lichess AI game creation before closing."
            )
            event.ignore()
            return
        if (
            self._lichess_game_action_thread is not None
            and self._lichess_game_action_thread.isRunning()
        ):
            self._close_pending = True
            self._lichess_status.setText(
                "Waiting for the pending Lichess game control before closing."
            )
            event.ignore()
            return
        if (
            self._lichess_submission_thread is not None
            and self._lichess_submission_thread.isRunning()
        ):
            self._close_pending = True
            self._lichess_status.setText(
                "Waiting for the pending Lichess move submission before "
                "closing."
            )
            event.ignore()
            return
        if (
            self._lichess_worker is not None
            and self._lichess_thread is not None
            and self._lichess_thread.isRunning()
        ):
            self._close_pending = True
            self._lichess_status.setText(
                "Disconnecting from Lichess before closing."
            )
            self._lichess_worker.request_stop()
            event.ignore()
            return
        offline_clock = getattr(self, "_offline_clock", None)
        if offline_clock is not None:
            offline_clock.pause()
            self._persist_offline_clock()
            self._settings.sync()
        if not self._lichess_layout_active:
            _save_window_placement(self, self._settings)
        telemetry = getattr(self, "_live_gameplay_telemetry", None)
        if telemetry is not None:
            telemetry.discard(reason="application-close")
        evidence = getattr(self, "_offline_move_evidence", None)
        if evidence is not None:
            evidence.close()
        reader = getattr(self, "_browser_clock_reader", None)
        if reader is not None:
            reader.stop()
            self._browser_clock_reader = None
        dispatcher = getattr(self, "_fresh_frame_dispatcher", None)
        if dispatcher is not None:
            dispatcher.stop()
        close_vision_tools(self)
        self._calibrator.cancel()
        CameraWindow._stop_continuous_calibration(self)
        self._alignment_monitor.clear()
        if self._camera is not None:
            self._camera.stop()
        CameraWindow._release_camera_awake(self)
        self._projector_window.close()
        self._runtime_diagnostics.close()
        event.accept()


def _parse_arguments(arguments: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect an empty physical chessboard using a USB camera."
    )
    parser.add_argument(
        "--camera",
        default=None,
        help="Initial camera index or unique part of its displayed name.",
    )
    return parser.parse_args(arguments)


def run(arguments: list[str] | None = None) -> int:
    parsed = _parse_arguments(sys.argv[1:] if arguments is None else arguments)
    application = QApplication(sys.argv)
    try:
        window = CameraWindow(parsed.camera)
    except RuntimeError as error:
        _show_message(None, "Camera error", str(error))
        return 1

    window.show()
    return application.exec()
