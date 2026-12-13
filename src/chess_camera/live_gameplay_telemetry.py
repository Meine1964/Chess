"""Observational gameplay measurements, independent of experiment reports."""

from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from logging import getLogger
from math import ceil, isfinite
from os import environ
from pathlib import Path
import sqlite3
from statistics import median
from sys import platform
from time import monotonic
from typing import Literal
from uuid import uuid4

from .chess_position import Position

GameplayMode = Literal["offline", "lichess"]

_LOGGER = getLogger(__name__)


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


@contextmanager
def _connect(path: Path) -> Iterator[sqlite3.Connection]:
    with closing(sqlite3.connect(path, timeout=0.1)) as connection, connection:
        yield connection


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


class LiveGameplayTelemetry:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path if path is not None else live_gameplay_path()
        self._attempt: _MoveAttempt | None = None
        self._offline_game: object | None = None
        self._offline_id: str | None = None
        self._eligible_at_this_tick: float | None = None
        self._frame_counted_this_tick = False
        self._write_failed = False

    def begin_tick(self) -> float:
        self._eligible_at_this_tick = None
        self._frame_counted_this_tick = False
        return monotonic()

    def finish_tick(self, started: float) -> None:
        if self._eligible_at_this_tick is None:
            self.pause(started)

    def discard(self) -> None:
        self._attempt = None

    def reset_offline_game(self) -> None:
        self._offline_game = None
        self._offline_id = None
        self.discard()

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
            sample = self._attempt = _MoveAttempt(model_digest, mode, game_id, position, expected_uci)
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

    def accept(self, move_kind: str, *, at: float) -> None:
        self.pause(at)
        sample = self._attempt
        self.discard()
        if sample is None or sample.mixed_models:
            return
        self._write(
            "INSERT INTO accepted_moves VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                sample.model_digest, sample.mode, sample.game_id, move_kind,
                datetime.now(timezone.utc).isoformat(), sample.seconds, sample.eligible_frames,
                int(sample.occupancy_used), int(sample.colour_used), sample.uncertain_occupancy,
                sample.uncertain_colour, max(0, sample.verifications - 1),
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
            "INSERT INTO reviewed_moves VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                model_digest, mode, game_id, move_kind, datetime.now(timezone.utc).isoformat(),
                expected_uci, accepted_uci, observation_seconds,
            ),
        )

    def _write(self, sql: str, parameters: tuple[object, ...]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with _connect(self.path) as connection:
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
                connection.execute(sql, parameters)
        except (OSError, sqlite3.Error) as error:
            if not self._write_failed:
                _LOGGER.warning("Could not persist live gameplay measurements: %s", error)
            self._write_failed = True
        else:
            self._write_failed = False
