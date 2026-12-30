"""Observational gameplay measurements, independent of experiment reports."""

from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from logging import getLogger
from math import ceil, isfinite
from os import environ
from pathlib import Path
import sqlite3
from statistics import median
from sys import platform
from time import monotonic
from typing import Callable, Literal
from uuid import uuid4

from .chess_position import Position

GameplayMode = Literal["offline", "lichess"]

_LOGGER = getLogger(__name__)


def _json_text(value: object) -> str:
    def convert(item: object) -> object:
        scalar = getattr(item, "item", None)
        return scalar() if callable(scalar) else repr(item)

    try:
        return json.dumps(value, sort_keys=True, default=convert)
    except (TypeError, ValueError) as error:
        _LOGGER.warning("Could not serialize live gameplay telemetry details: %s", error)
        return "{}"


def live_gameplay_path() -> Path:
    if platform == "win32":
        root = Path(environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif platform == "darwin":
        root = Path.home() / "Library" / "Application Support"
    else:
        root = Path(environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return root / "ChessProject" / "ChessCamera" / "live-gameplay-v1.sqlite3"


@dataclass(frozen=True)
class LiveGameplayTiming:
    accepted_moves: int
    median_seconds: float | None
    p95_seconds: float | None
    eligible_frames: int
    occupancy_moves: int
    colour_moves: int
    uncertain_occupancy_predictions: int
    uncertain_colour_predictions: int
    verification_retries: int


@dataclass(frozen=True)
class LiveGameplaySummary:
    ai: LiveGameplayTiming
    skipped: LiveGameplayTiming
    reviewed_moves: int | None
    missed_moves: int | None
    wrong_acceptances: int | None


@dataclass(frozen=True)
class OfflineMoveTiming:
    recorded_at: str
    outcome: str
    uci: str | None
    san: str | None
    move_kind: str
    seconds: float
    wall_seconds: float | None
    recognition_wall_seconds: float | None
    promotion_selection_seconds: float | None
    eligible_frames: int
    verification_retries: int
    occupancy_used: bool
    colour_used: bool
    state_counts: dict[str, int]
    end_reason: str | None
    last_message: str | None


_ACCEPTED_MOVE_COLUMNS = {
    "uci": "TEXT",
    "san": "TEXT",
    "wall_seconds": "REAL",
    "recognition_wall_seconds": "REAL",
    "promotion_selection_seconds": "REAL",
    "state_counts": "TEXT NOT NULL DEFAULT '{}'",
    "state_seconds": "TEXT NOT NULL DEFAULT '{}'",
    "tracker_seconds": "REAL NOT NULL DEFAULT 0",
    "occupancy_seconds": "REAL NOT NULL DEFAULT 0",
    "decision_details": "TEXT NOT NULL DEFAULT '{}'",
    "scheduler_details": "TEXT NOT NULL DEFAULT '[]'",
    "obstruction_details": "TEXT NOT NULL DEFAULT '[]'",
    "stage_seconds": "TEXT NOT NULL DEFAULT '{}'",
    "ui_update_seconds": "REAL",
    "projector_request_seconds": "REAL",
}

_UNRESOLVED_ATTEMPT_COLUMNS = {
    "scheduler_details": "TEXT NOT NULL DEFAULT '[]'",
    "obstruction_details": "TEXT NOT NULL DEFAULT '[]'",
    "stage_seconds": "TEXT NOT NULL DEFAULT '{}'",
}

_MAX_OBSERVATIONS = 128


@contextmanager
def _connect(path: Path) -> Iterator[sqlite3.Connection]:
    with closing(sqlite3.connect(path, timeout=0.1)) as connection, connection:
        yield connection


def _ensure_schema(connection: sqlite3.Connection) -> None:
    connection.execute("""
        CREATE TABLE IF NOT EXISTS accepted_moves (
            model_digest TEXT, mode TEXT, game_id TEXT, move_kind TEXT,
            recorded_at TEXT, seconds REAL, eligible_frames INTEGER,
            occupancy_used INTEGER, colour_used INTEGER, uncertain_occupancy INTEGER,
            uncertain_colour INTEGER, verification_retries INTEGER
        )
    """)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS reviewed_moves (
            model_digest TEXT, mode TEXT, game_id TEXT, move_kind TEXT,
            recorded_at TEXT, expected_uci TEXT, accepted_uci TEXT, observation_seconds REAL
        )
    """)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS unresolved_attempts (
            model_digest TEXT, mode TEXT, game_id TEXT, recorded_at TEXT,
            end_reason TEXT, seconds REAL, wall_seconds REAL, eligible_frames INTEGER,
            occupancy_used INTEGER, colour_used INTEGER, uncertain_occupancy INTEGER,
            uncertain_colour INTEGER, verification_retries INTEGER,
            state_counts TEXT NOT NULL DEFAULT '{}',
            state_seconds TEXT NOT NULL DEFAULT '{}',
            tracker_seconds REAL NOT NULL DEFAULT 0,
            occupancy_seconds REAL NOT NULL DEFAULT 0,
            decision_details TEXT NOT NULL DEFAULT '{}',
            last_message TEXT
        )
    """)
    for table, columns in (
        ("accepted_moves", _ACCEPTED_MOVE_COLUMNS),
        ("unresolved_attempts", _UNRESOLVED_ATTEMPT_COLUMNS),
    ):
        existing = {
            str(row[1]) for row in connection.execute(f"PRAGMA table_info({table})")
        }
        for name, declaration in columns.items():
            if name not in existing:
                connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")


def _timing(rows: list[sqlite3.Row]) -> LiveGameplayTiming:
    durations = sorted(row["seconds"] for row in rows)
    return LiveGameplayTiming(
        len(rows),
        median(durations) if durations else None,
        durations[ceil(0.95 * len(durations)) - 1] if durations else None,
        sum(row["eligible_frames"] for row in rows),
        sum(row["occupancy_used"] for row in rows),
        sum(row["colour_used"] for row in rows),
        sum(row["uncertain_occupancy"] for row in rows),
        sum(row["uncertain_colour"] for row in rows),
        sum(row["verification_retries"] for row in rows),
    )


def query_live_gameplay(
    model_digest: str, *, path: Path | None = None, mode: GameplayMode | None = None,
    game_id: str | None = None, move_kind: str | None = None,
) -> LiveGameplaySummary:
    """Read one model's live results, optionally scoped to a game, mode or move kind."""
    path = path if path is not None else live_gameplay_path()
    if not path.exists():
        return LiveGameplaySummary(_timing([]), _timing([]), None, None, None)
    params = (model_digest, mode, mode, game_id, game_id, move_kind, move_kind)
    filter_sql = """
        WHERE model_digest = ? AND (? IS NULL OR mode = ?)
        AND (? IS NULL OR game_id = ?) AND (? IS NULL OR move_kind = ?)
    """
    with _connect(path) as connection:
        _ensure_schema(connection)
        connection.row_factory = sqlite3.Row
        rows = connection.execute("SELECT * FROM accepted_moves " + filter_sql, params).fetchall()
        review = connection.execute(
            "SELECT COUNT(*), SUM(accepted_uci IS NULL), "
            "SUM(accepted_uci IS NOT NULL AND accepted_uci <> expected_uci) "
            "FROM reviewed_moves " + filter_sql, params,
        ).fetchone()
    ai, skipped = [], []
    for row in rows:
        (ai if row["occupancy_used"] or row["colour_used"] else skipped).append(row)
    return LiveGameplaySummary(
        _timing(ai), _timing(skipped), review[0] or None, review[1], review[2],
    )


def query_offline_timing(
    *, path: Path | None = None, game_id: str | None = None,
) -> tuple[str | None, tuple[OfflineMoveTiming, ...]]:
    """Return one Offline game's accepted moves and unresolved attempts."""
    path = path if path is not None else live_gameplay_path()
    if not path.exists():
        return game_id, ()
    with _connect(path) as connection:
        _ensure_schema(connection)
        connection.row_factory = sqlite3.Row
        if game_id is None:
            latest = connection.execute(
                """
                SELECT game_id FROM (
                    SELECT game_id, recorded_at FROM accepted_moves WHERE mode = 'offline'
                    UNION ALL
                    SELECT game_id, recorded_at FROM unresolved_attempts WHERE mode = 'offline'
                ) ORDER BY recorded_at DESC LIMIT 1
                """
            ).fetchone()
            game_id = None if latest is None else str(latest["game_id"])
        if game_id is None:
            return None, ()
        rows = connection.execute(
            """
            SELECT recorded_at, 'accepted' AS outcome, uci, san, move_kind,
                   seconds, wall_seconds, recognition_wall_seconds,
                   promotion_selection_seconds, eligible_frames, verification_retries,
                   occupancy_used, colour_used, state_counts,
                   NULL AS end_reason, NULL AS last_message
            FROM accepted_moves WHERE mode = 'offline' AND game_id = ?
            UNION ALL
            SELECT recorded_at, 'unresolved' AS outcome, NULL AS uci, NULL AS san,
                   'unresolved' AS move_kind, seconds, wall_seconds,
                   wall_seconds AS recognition_wall_seconds,
                   NULL AS promotion_selection_seconds,
                   eligible_frames, verification_retries, occupancy_used,
                   colour_used, state_counts,
                   end_reason, last_message
            FROM unresolved_attempts WHERE mode = 'offline' AND game_id = ?
            ORDER BY recorded_at
            """,
            (game_id, game_id),
        ).fetchall()
    return game_id, tuple(
        OfflineMoveTiming(
            str(row["recorded_at"]), str(row["outcome"]), row["uci"], row["san"],
            str(row["move_kind"]), float(row["seconds"]), row["wall_seconds"],
            (
                row["wall_seconds"]
                if row["recognition_wall_seconds"] is None
                else row["recognition_wall_seconds"]
            ),
            row["promotion_selection_seconds"],
            int(row["eligible_frames"]), int(row["verification_retries"]),
            bool(row["occupancy_used"]), bool(row["colour_used"]),
            json.loads(row["state_counts"] or "{}"), row["end_reason"],
            row["last_message"],
        )
        for row in rows
    )


@dataclass
class _MoveAttempt:
    model_digest: str
    mode: GameplayMode
    game_id: str
    position: Position
    expected_uci: str | None
    last_frame: object | None = None
    last_verified_frame: object | None = None
    started: float | None = None
    seconds: float = 0.0
    eligible_frames: int = 0
    verifications: int = 0
    pending_uncertain_occupancy: int = 0
    uncertain_occupancy: int = 0
    uncertain_colour: int = 0
    occupancy_used: bool = False
    colour_used: bool = False
    mixed_models: bool = False
    wall_started: float | None = None
    recognition_wall_seconds: float | None = None
    promotion_selection_started: float | None = None
    state_counts: dict[str, int] = field(default_factory=dict)
    state_seconds: dict[str, float] = field(default_factory=dict)
    last_state: str | None = None
    last_state_at: float | None = None
    tracker_seconds: float = 0.0
    occupancy_seconds: float = 0.0
    decision_details: dict[str, object] = field(default_factory=dict)
    last_message: str | None = None
    scheduler_details: list[dict[str, object]] = field(default_factory=list)
    obstruction_details: list[dict[str, object]] = field(default_factory=list)
    stage_seconds: dict[str, float] = field(default_factory=dict)


class LiveGameplayTelemetry:
    def __init__(
        self,
        path: Path | None = None,
        *,
        on_unresolved: Callable[[str], object] | None = None,
    ) -> None:
        self.path = path if path is not None else live_gameplay_path()
        self._on_unresolved = on_unresolved
        self._attempt: _MoveAttempt | None = None
        self._offline_game: object | None = None
        self._offline_id: str | None = None
        self._eligible_at_this_tick: float | None = None
        self._frame_counted_this_tick = False
        self._write_failed = False
        self._pending_scheduler_details: list[dict[str, object]] = []
        self._pending_obstruction_details: list[dict[str, object]] = []
        self._pending_acceptance: tuple[int, float, float | None] | None = None

    @staticmethod
    def _append_observation(
        observations: list[dict[str, object]],
        details: dict[str, object],
    ) -> None:
        observations.append(details)
        if len(observations) > _MAX_OBSERVATIONS:
            del observations[:-_MAX_OBSERVATIONS]

    def scheduler_observation(
        self,
        *,
        sequence: int,
        frame_age_seconds: float,
        start_interval_seconds: float | None,
        processing_seconds: float,
        coalesced_frames: int,
    ) -> None:
        details: dict[str, object] = {
            "sequence": sequence,
            "frame_age_ms": round(max(0.0, frame_age_seconds) * 1000, 3),
            "start_interval_ms": (
                None
                if start_interval_seconds is None
                else round(max(0.0, start_interval_seconds) * 1000, 3)
            ),
            "processing_ms": round(max(0.0, processing_seconds) * 1000, 3),
            "coalesced_frames": max(0, coalesced_frames),
        }
        target = (
            self._pending_scheduler_details
            if self._attempt is None
            else self._attempt.scheduler_details
        )
        self._append_observation(target, details)

    def obstruction_observation(
        self,
        *,
        decision: str,
        probability: float,
        inference_seconds: float,
        blocking: bool,
        clear_count: int,
        clear_duration_ms: float,
        observation_gap_ms: float | None,
        reset_reason: str | None,
    ) -> None:
        details: dict[str, object] = {
            "decision": decision,
            "probability": round(probability, 6),
            "inference_ms": round(max(0.0, inference_seconds) * 1000, 3),
            "blocking": blocking,
            "clear_count": max(0, clear_count),
            "clear_duration_ms": round(max(0.0, clear_duration_ms), 3),
            "observation_gap_ms": (
                None
                if observation_gap_ms is None
                else round(max(0.0, observation_gap_ms), 3)
            ),
            "reset_reason": reset_reason,
        }
        target = (
            self._pending_obstruction_details
            if self._attempt is None
            else self._attempt.obstruction_details
        )
        self._append_observation(target, details)

    def processing_stage(self, stage: str, seconds: float) -> None:
        sample = self._attempt
        if sample is None:
            return
        sample.stage_seconds[stage] = (
            sample.stage_seconds.get(stage, 0.0) + max(0.0, seconds)
        )

    def begin_tick(self) -> float:
        self._eligible_at_this_tick = None
        self._frame_counted_this_tick = False
        return monotonic()

    def finish_tick(self, started: float) -> None:
        if self._eligible_at_this_tick is None:
            self.pause(started)

    @property
    def offline_game_id(self) -> str | None:
        return self._offline_id

    def active_offline_timing(self, *, at: float | None = None) -> OfflineMoveTiming | None:
        sample = self._attempt
        relevant = {
            "ambiguous", "candidate", "pending-capture", "pending-castling",
            "pending-en-passant", "waiting-for-clear",
        }
        if (
            sample is None
            or sample.mode != "offline"
            or not relevant.intersection(sample.state_counts)
        ):
            return None
        current = monotonic() if at is None else at
        seconds = sample.seconds + (
            0.0 if sample.started is None else max(0.0, current - sample.started)
        )
        wall_seconds = (
            None if sample.wall_started is None
            else max(0.0, current - sample.wall_started)
        )
        return OfflineMoveTiming(
            "", "active", None, None, "unresolved", seconds, wall_seconds,
            wall_seconds, None,
            sample.eligible_frames, max(0, sample.verifications - 1),
            sample.occupancy_used, sample.colour_used, sample.state_counts.copy(),
            None, sample.last_message,
        )

    def discard(
        self,
        *,
        reason: str = "abandoned",
        at: float | None = None,
        message: str | None = None,
    ) -> None:
        self._finish_unresolved(
            reason,
            monotonic() if at is None else at,
            message=message,
        )

    def reset_offline_game(self) -> None:
        self.discard(reason="game-reset")
        self._offline_game = None
        self._offline_id = None

    def adopt_offline_game(self, game: object) -> None:
        """Keep the session ID when inferred turn selects another LegalGame object."""
        if self._offline_id is not None:
            self._offline_game = game

    def frame(
        self, *, model_digest: str, mode: GameplayMode, game: object,
        position: Position, frame: object, at: float, expected_uci: str | None = None,
    ) -> None:
        if mode == "offline":
            if self._offline_game is not game or self._offline_id is None:
                self._offline_game, self._offline_id = game, uuid4().hex
            game_id = self._offline_id
        else:
            if not isinstance(game, str):
                return
            game_id = game
        if self._eligible_at_this_tick is None:
            self._eligible_at_this_tick = at
        sample = self._attempt
        if sample is None or (
            sample.model_digest, sample.mode, sample.game_id, sample.position, sample.expected_uci,
        ) != (
            model_digest, mode, game_id, position, expected_uci,
        ):
            if sample is not None:
                self._finish_unresolved("observation-changed", at)
            sample = self._attempt = _MoveAttempt(
                model_digest, mode, game_id, position, expected_uci,
                scheduler_details=self._pending_scheduler_details,
                obstruction_details=self._pending_obstruction_details,
            )
            self._pending_scheduler_details = []
            self._pending_obstruction_details = []
        if sample.wall_started is None:
            sample.wall_started = at
        if sample.started is None:
            sample.started = at
        if sample.last_frame is not frame:
            sample.eligible_frames += 1
            sample.last_frame = frame
            self._frame_counted_this_tick = True

    def block_frame(self, at: float) -> None:
        """A tracker obstruction can invalidate a frame already counted by occupancy."""
        sample = self._attempt
        if sample is not None:
            if self._frame_counted_this_tick:
                sample.eligible_frames -= 1
                sample.last_frame = None
                self._frame_counted_this_tick = False
            sample.pending_uncertain_occupancy = 0
        self.pause(self._eligible_at_this_tick if self._eligible_at_this_tick is not None else at)
        self._eligible_at_this_tick = None

    def pause(self, at: float) -> None:
        sample = self._attempt
        if sample is not None and sample.started is not None:
            sample.seconds += max(0.0, at - sample.started)
            sample.started = None

    def start_promotion_selection(self, at: float) -> None:
        """Mark the end of camera recognition before operator piece selection."""
        self.pause(at)
        sample = self._attempt
        if sample is None:
            return
        sample.recognition_wall_seconds = (
            None
            if sample.wall_started is None
            else max(0.0, at - sample.wall_started)
        )
        sample.promotion_selection_started = at

    def occupancy_prediction(self, uncertain: int) -> None:
        if self._attempt is not None:
            self._attempt.pending_uncertain_occupancy += uncertain

    def verification(
        self, *, occupancy_used: bool = False, colour_digest: str | None = None,
        uncertain_colour: int = 0,
    ) -> None:
        sample = self._attempt
        if sample is None:
            return
        if sample.last_verified_frame is not sample.last_frame:
            sample.last_verified_frame = sample.last_frame
            sample.verifications += 1
        if occupancy_used:
            sample.occupancy_used = True
            sample.uncertain_occupancy += sample.pending_uncertain_occupancy
            sample.pending_uncertain_occupancy = 0
        if colour_digest is not None:
            sample.colour_used = True
            sample.mixed_models |= sample.model_digest != colour_digest
            sample.uncertain_colour += uncertain_colour

    def tracker_update(
        self, state: str, *, at: float, seconds: float,
        decision_details: dict[str, object] | None = None,
        message: str | None = None,
    ) -> None:
        sample = self._attempt
        if sample is None:
            return
        previous_uci = sample.decision_details.get("uci")
        proposed_uci = (
            None if decision_details is None else decision_details.get("uci")
        )
        if (
            isinstance(previous_uci, str)
            and isinstance(proposed_uci, str)
            and previous_uci != proposed_uci
        ):
            sample = self._split_changed_candidate(sample, at)
        if sample.last_state is not None and sample.last_state_at is not None:
            elapsed = max(0.0, at - sample.last_state_at)
            sample.state_seconds[sample.last_state] = (
                sample.state_seconds.get(sample.last_state, 0.0) + elapsed
            )
        sample.state_counts[state] = sample.state_counts.get(state, 0) + 1
        sample.last_state = state
        sample.last_state_at = at
        sample.tracker_seconds += max(0.0, seconds)
        if decision_details:
            sample.decision_details = decision_details
        if message:
            sample.last_message = message

    def _split_changed_candidate(
        self,
        sample: _MoveAttempt,
        at: float,
    ) -> _MoveAttempt:
        current_frame = sample.last_frame
        pending_uncertain = sample.pending_uncertain_occupancy
        if self._frame_counted_this_tick and sample.eligible_frames > 0:
            sample.eligible_frames -= 1
        sample.pending_uncertain_occupancy = 0
        self.pause(at)
        self._finish_unresolved("candidate-changed", at)
        replacement = _MoveAttempt(
            sample.model_digest,
            sample.mode,
            sample.game_id,
            sample.position,
            sample.expected_uci,
            last_frame=current_frame,
            started=at,
            eligible_frames=1,
            pending_uncertain_occupancy=pending_uncertain,
            wall_started=at,
            scheduler_details=sample.scheduler_details.copy(),
            obstruction_details=sample.obstruction_details.copy(),
            stage_seconds=sample.stage_seconds.copy(),
        )
        self._attempt = replacement
        return replacement

    def occupancy_processing(self, seconds: float) -> None:
        if self._attempt is not None:
            self._attempt.occupancy_seconds += max(0.0, seconds)

    def accept(
        self, move_kind: str, *, at: float, uci: str | None = None,
        san: str | None = None,
    ) -> int | None:
        self.pause(at)
        sample = self._attempt
        self._attempt = None
        if sample is None or sample.mixed_models:
            return None
        if sample.last_state is not None and sample.last_state_at is not None:
            sample.state_seconds[sample.last_state] = (
                sample.state_seconds.get(sample.last_state, 0.0)
                + max(0.0, at - sample.last_state_at)
            )
        wall_seconds = (
            None if sample.wall_started is None
            else max(0.0, at - sample.wall_started)
        )
        recognition_wall_seconds = (
            wall_seconds
            if sample.recognition_wall_seconds is None
            else sample.recognition_wall_seconds
        )
        promotion_selection_seconds = (
            None
            if sample.promotion_selection_started is None
            else max(0.0, at - sample.promotion_selection_started)
        )
        rowid = self._write(
            """
            INSERT INTO accepted_moves (
                model_digest, mode, game_id, move_kind, recorded_at, seconds,
                eligible_frames, occupancy_used, colour_used, uncertain_occupancy,
                uncertain_colour, verification_retries, uci, san, wall_seconds,
                recognition_wall_seconds, promotion_selection_seconds,
                state_counts, state_seconds, tracker_seconds, occupancy_seconds,
                decision_details, scheduler_details, obstruction_details,
                stage_seconds
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sample.model_digest, sample.mode, sample.game_id, move_kind,
                datetime.now(timezone.utc).isoformat(), sample.seconds, sample.eligible_frames,
                int(sample.occupancy_used), int(sample.colour_used), sample.uncertain_occupancy,
                sample.uncertain_colour, max(0, sample.verifications - 1),
                uci, san, wall_seconds,
                recognition_wall_seconds, promotion_selection_seconds,
                _json_text(sample.state_counts),
                _json_text(
                    {
                        key: round(value, 6)
                        for key, value in sample.state_seconds.items()
                    }
                ),
                sample.tracker_seconds, sample.occupancy_seconds,
                _json_text(sample.decision_details),
                _json_text(sample.scheduler_details),
                _json_text(sample.obstruction_details),
                _json_text({
                    key: round(value, 6)
                    for key, value in sample.stage_seconds.items()
                }),
            ),
        )
        self._pending_acceptance = (
            None if rowid is None else (rowid, at, None)
        )
        return rowid

    def mark_ui_updated(self, *, at: float) -> None:
        pending = self._pending_acceptance
        if pending is None:
            return
        rowid, accepted_at, _ = pending
        self._pending_acceptance = (
            rowid,
            accepted_at,
            max(0.0, at - accepted_at),
        )

    def mark_projector_requested(self, *, at: float) -> None:
        pending = self._pending_acceptance
        self._pending_acceptance = None
        if pending is None:
            return
        rowid, accepted_at, ui_seconds = pending
        self._write(
            """
            UPDATE accepted_moves
            SET ui_update_seconds = ?, projector_request_seconds = ?
            WHERE rowid = ?
            """,
            (
                ui_seconds,
                max(0.0, at - accepted_at),
                rowid,
            ),
        )

    def record_reviewed_move(
        self, model_digest: str, mode: GameplayMode, game_id: str, move_kind: str,
        *, expected_uci: str, accepted_uci: str | None, observation_seconds: float,
    ) -> None:
        """Record independently verified execution within a predeclared review window."""
        if not expected_uci or not isfinite(observation_seconds) or observation_seconds <= 0:
            raise ValueError("A reviewed move requires an expected move and a finite positive window.")
        self._write(
            """
            INSERT INTO reviewed_moves (
                model_digest, mode, game_id, move_kind, recorded_at, expected_uci,
                accepted_uci, observation_seconds
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                model_digest, mode, game_id, move_kind, datetime.now(timezone.utc).isoformat(),
                expected_uci, accepted_uci, observation_seconds,
            ),
        )

    def _finish_unresolved(
        self,
        reason: str,
        at: float,
        *,
        message: str | None = None,
    ) -> None:
        sample = self._attempt
        self._attempt = None
        if sample is None:
            return
        relevant = {
            "ambiguous", "candidate", "pending-capture", "pending-castling",
            "pending-en-passant", "waiting-for-clear", "accepted",
        }
        if not relevant.intersection(sample.state_counts):
            return
        if message is not None:
            sample.last_message = message
        if sample.started is not None:
            sample.seconds += max(0.0, at - sample.started)
        if sample.last_state is not None and sample.last_state_at is not None:
            sample.state_seconds[sample.last_state] = (
                sample.state_seconds.get(sample.last_state, 0.0)
                + max(0.0, at - sample.last_state_at)
            )
        wall_seconds = (
            None if sample.wall_started is None
            else max(0.0, at - sample.wall_started)
        )
        self._write(
            """
            INSERT INTO unresolved_attempts (
                model_digest, mode, game_id, recorded_at, end_reason, seconds,
                wall_seconds, eligible_frames, occupancy_used, colour_used,
                uncertain_occupancy, uncertain_colour, verification_retries,
                state_counts, state_seconds, tracker_seconds, occupancy_seconds,
                decision_details, last_message, scheduler_details,
                obstruction_details, stage_seconds
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sample.model_digest, sample.mode, sample.game_id,
                datetime.now(timezone.utc).isoformat(), reason, sample.seconds,
                wall_seconds, sample.eligible_frames, int(sample.occupancy_used),
                int(sample.colour_used), sample.uncertain_occupancy,
                sample.uncertain_colour, max(0, sample.verifications - 1),
                _json_text(sample.state_counts),
                _json_text({
                    key: round(value, 6)
                    for key, value in sample.state_seconds.items()
                }),
                sample.tracker_seconds, sample.occupancy_seconds,
                _json_text(sample.decision_details), sample.last_message,
                _json_text(sample.scheduler_details),
                _json_text(sample.obstruction_details),
                _json_text({
                    key: round(value, 6)
                    for key, value in sample.stage_seconds.items()
                }),
            ),
        )
        if self._on_unresolved is not None:
            self._on_unresolved(reason)

    def _write(
        self,
        sql: str,
        parameters: tuple[object, ...],
    ) -> int | None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with _connect(self.path) as connection:
                _ensure_schema(connection)
                cursor = connection.execute(sql, parameters)
                rowid = cursor.lastrowid
        except (OSError, sqlite3.Error) as error:
            if not self._write_failed:
                _LOGGER.warning("Could not persist live gameplay measurements: %s", error)
            self._write_failed = True
            return None
        else:
            self._write_failed = False
            return rowid
