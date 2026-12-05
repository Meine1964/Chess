"""Passive collection: no detector or game-state decisions are made here."""

import json
import re
import sqlite3
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Empty, Full, Queue, SimpleQueue
from threading import Event, Lock, Thread
from uuid import uuid4

import chess
import cv2

from .board_detector import FloatArray, ImageArray
from .chess_position import Position, square_name
from .chessboard_widget import rotate_square
from .vision_data import (
    VisionDataset, VisionSample, coverage, demonstration_samples,
    normalize_view, ring_coverage, utc_now,
)

COLLECTION_ERRORS = (OSError, ValueError, sqlite3.Error, cv2.error)


@dataclass(frozen=True)
class Capture:
    frame: ImageArray
    grid: FloatArray
    position: Position
    previous: Position
    turns: int
    game_key: str
    move_id: str
    finished: bool = False
    full_position_snapshot: bool = False
    projector_state: str = "black"
    board_illumination_percent: int = 20


@dataclass(frozen=True)
class HandCapture:
    frame: ImageArray
    grid: FloatArray
    crossing: bool
    uncertain: bool = False
    turns: int | None = None
    deduplicate: bool = True
    projector_state: str = "unknown"
    model_probability: float | None = None
    edge_case_candidate: bool = False


@dataclass(frozen=True)
class AiOccupancyCapture:
    frame: ImageArray
    grid: FloatArray
    probabilities: tuple[float, ...]
    threshold: float
    model_digest: str
    turns: int


@dataclass(frozen=True)
class PieceColourAiCapture:
    frame: ImageArray
    grid: FloatArray
    probabilities: tuple[float | None, ...]
    confidence_threshold: float
    model_digest: str
    turns: int


def ai_occupancy_correction_samples(
    capture: AiOccupancyCapture,
    logical_squares: tuple[tuple[int, int], ...],
    session: str,
) -> list[VisionSample]:
    if (
        len(capture.probabilities) != 64
        or capture.turns not in range(4)
        or not 0.0 < capture.threshold < 1.0
    ):
        raise ValueError("Invalid Occupancy AI correction capture.")
    view = normalize_view(capture.frame, capture.grid)
    captured_at = utc_now()
    samples: list[VisionSample] = []
    for logical in dict.fromkeys(logical_squares):
        if logical[0] not in range(8) or logical[1] not in range(8):
            raise ValueError("Invalid correction square.")
        physical = rotate_square(*logical, capture.turns)
        probability = capture.probabilities[physical[0] * 8 + physical[1]]
        if not 0.0 <= probability <= 1.0:
            raise ValueError("Invalid Occupancy AI probability.")
        predicted = (
            "occupied" if probability >= capture.threshold else "empty"
        )
        corrected = "empty" if predicted == "occupied" else "occupied"
        crop, valid = view.square(*physical)
        samples.append(VisionSample(
            "occupancy",
            corrected,
            {"crop": crop, "valid": valid},
            {
                "schema_version": 1,
                "source": "occupancy-ai-user-correction",
                "label_source": "user-correction",
                "label_strength": "reviewed",
                "captured_at": captured_at,
                "physical_square": list(physical),
                "algebraic_square": square_name(logical),
                "quarter_turns": capture.turns,
                "valid_fraction": coverage(valid),
                "transform": view.transform.tolist(),
                "camera_grid": capture.grid.tolist(),
                "pixels_per_square": view.pixels_per_square,
                "model_probability": probability,
                "model_threshold": capture.threshold,
                "model_digest": capture.model_digest,
                "original_prediction": predicted,
                "projector_state": "black",
                "collection_phase": 1,
                "setup_id": "live-ai-correction",
                "full_position_snapshot": False,
            },
            session,
        ))
    return samples


def piece_colour_correction_samples(
    capture: PieceColourAiCapture,
    logical_colours: dict[tuple[int, int], str],
    session: str,
) -> list[VisionSample]:
    if (
        len(capture.probabilities) != 64
        or capture.turns not in range(4)
        or not 0.5 < capture.confidence_threshold < 1.0
    ):
        raise ValueError("Invalid Piece Colour AI correction capture.")
    view = normalize_view(capture.frame, capture.grid)
    captured_at = utc_now()
    samples: list[VisionSample] = []
    for logical, corrected in logical_colours.items():
        if (
            logical[0] not in range(8)
            or logical[1] not in range(8)
            or corrected not in ("white", "black")
        ):
            raise ValueError("Invalid piece-colour correction.")
        physical = rotate_square(*logical, capture.turns)
        probability = capture.probabilities[physical[0] * 8 + physical[1]]
        if probability is None:
            raise ValueError(
                f"{square_name(logical)} is not AI-occupied in this result."
            )
        if not 0.0 <= probability <= 1.0:
            raise ValueError("Invalid Piece Colour AI probability.")
        threshold = capture.confidence_threshold
        predicted = (
            "white" if probability >= threshold else (
                "black" if probability <= 1.0 - threshold else "uncertain"
            )
        )
        crop, valid = view.square(*physical)
        samples.append(VisionSample(
            "occupancy",
            "occupied",
            {"crop": crop, "valid": valid},
            {
                "schema_version": 1,
                "source": "piece-colour-ai-user-correction",
                "label_source": "user-correction",
                "label_strength": "reviewed",
                "piece_colour": corrected,
                "piece_colour_source": "reviewer",
                "piece_type": "unknown",
                "piece_type_source": "unknown",
                "captured_at": captured_at,
                "physical_square": list(physical),
                "algebraic_square": square_name(logical),
                "quarter_turns": capture.turns,
                "valid_fraction": coverage(valid),
                "transform": view.transform.tolist(),
                "camera_grid": capture.grid.tolist(),
                "pixels_per_square": view.pixels_per_square,
                "piece_colour_ai_white_probability": probability,
                "piece_colour_ai_confidence_threshold": threshold,
                "piece_colour_ai_model_digest": capture.model_digest,
                "piece_colour_ai_original_prediction": predicted,
                "projector_state": "black",
                "collection_phase": 1,
                "setup_id": "live-piece-colour-correction",
                "full_position_snapshot": False,
            },
            session,
        ))
    return samples


@dataclass(frozen=True)
class RecordedDemo:
    frame: ImageArray
    grid: FloatArray
    turns: int | None = None


@dataclass(frozen=True)
class EndGame:
    pass


def occupancy_samples(
    capture: Capture, session: str, sequence: int, *,
    phase: int = 1, setup_id: str = "setup-01",
) -> list[VisionSample]:
    if capture.turns not in range(4):
        raise ValueError("Invalid board orientation.")
    if not 0 <= capture.board_illumination_percent <= 100:
        raise ValueError("Invalid board-illumination percentage.")
    view = normalize_view(capture.frame, capture.grid)
    if capture.full_position_snapshot:
        selected = {
            (row, column) for row in range(8) for column in range(8)
        }
    else:
        selected = {
            square
            for square in capture.previous.keys() | capture.position.keys()
            if capture.previous.get(square) != capture.position.get(square)
        }
        removed = [
            square for square in selected
            if square in capture.previous and square not in capture.position
        ]
        added = [
            square for square in selected
            if square not in capture.previous and square in capture.position
        ]
        if len(selected) != 2 or len(removed) != 1 or len(added) != 1:
            return []
    samples: list[VisionSample] = []
    for row, column in sorted(selected):
        physical = rotate_square(row, column, capture.turns)
        crop, valid = view.square(*physical)
        if coverage(valid) < 0.99:
            raise ValueError("Occupancy crop has less than 99% camera coverage.")
        piece = capture.position.get((row, column))
        samples.append(VisionSample(
            "occupancy", "occupied" if piece else "empty",
            {"crop": crop, "valid": valid},
            {
                "schema_version": 1, "label_source": "implicit-player-acceptance",
                "label_strength": "weak", "game": capture.game_key,
                "move": capture.move_id, "position_sequence": sequence,
                "burst": capture.move_id, "captured_at": utc_now(),
                "physical_square": list(physical),
                "algebraic_square": square_name((row, column)),
                "quarter_turns": capture.turns,
                "physical_edge_flags": [
                    edge for edge, condition in (
                        ("top", physical[0] == 0), ("bottom", physical[0] == 7),
                        ("left", physical[1] == 0), ("right", physical[1] == 7),
                    ) if condition
                ],
                "parity": (physical[0] + physical[1]) % 2,
                "square_colour": "light" if (row + column) % 2 == 0 else "dark",
                "piece_colour": "none" if piece is None else (
                    "white" if piece.isupper() else "black"
                ),
                "piece_colour_source": "logical-position",
                "piece_type": (
                    chess.piece_name(chess.Piece.from_symbol(piece).piece_type)
                    if piece is not None else "none"
                ),
                "piece_type_source": "logical-position",
                "valid_fraction": coverage(valid),
                "transform": view.transform.tolist(),
                "camera_grid": capture.grid.tolist(),
                "pixels_per_square": view.pixels_per_square,
                "projector_state": capture.projector_state,
                "board_illumination_percent": (
                    capture.board_illumination_percent
                ),
                "capture_settings": "not-available",
                "collection_phase": phase, "setup_id": setup_id,
                "full_position_snapshot": capture.full_position_snapshot,
            },
            session,
        ))
    return samples


class VisionCollector:
    def __init__(
        self, dataset: VisionDataset, quota_bytes: int, control_root: Path,
        *, queue_size: int = 4, phase: int = 1, setup_id: str = "setup-01",
    ) -> None:
        if quota_bytes <= 0:
            raise ValueError("Quota must be positive.")
        if phase not in range(1, 5) or re.fullmatch(r"[A-Za-z0-9._-]{1,64}", setup_id) is None:
            raise ValueError("Choose phase 1-4 and an anonymous setup alias (letters/digits/._-).")
        self.dataset = dataset
        self.phase, self.setup_id = phase, setup_id
        self.quota_bytes = quota_bytes
        self.control_root = control_root
        self.session = uuid4().hex
        self.jobs: Queue[tuple[
            int,
            str,
            Capture | HandCapture | AiOccupancyCapture | RecordedDemo | EndGame,
        ]] = Queue(
            maxsize=queue_size
        )
        self.generation = 0
        self.controls: SimpleQueue[tuple[str, str]] = SimpleQueue()
        self.messages: SimpleQueue[str] = SimpleQueue()
        self.stopped = Event()
        self.failed = Event()
        self.closed = Event()
        self.lifecycle = Lock()
        self.journal_lock = Lock()
        self.thread = Thread(target=self._run, name="vision-data-writer", daemon=True)
        self.thread.start()

    @property
    def active(self) -> bool:
        return not (self.stopped.is_set() or self.failed.is_set())

    @property
    def journal(self) -> Path:
        return self.control_root / f"{self.dataset.identity}-deletions.json"

    def _submit(
        self,
        kind: str,
        value: Capture | HandCapture | AiOccupancyCapture | RecordedDemo | EndGame,
    ) -> None:
        if not self.active:
            return
        try:
            self.jobs.put_nowait((self.generation, kind, value))
        except Full:
            self.failed.set()
            self.stopped.set()
            self.messages.put(
                f"Collection paused: writer queue full; {self.jobs.qsize() + 1} "
                "queued/new captures and any unconfirmed position are discarded."
            )

    def accepted(self, capture: Capture) -> None:
        self._submit("accepted", capture)

    def hand(self, capture: HandCapture) -> None:
        self._submit("hand", capture)

    def ai_occupancy(self, capture: AiOccupancyCapture) -> None:
        self._submit("ai-occupancy", capture)

    def recorded_demo(
        self, frame: ImageArray, grid: FloatArray, turns: int | None = None,
    ) -> None:
        self._submit("demo", RecordedDemo(frame.copy(), grid.copy(), turns))

    def end_game(self) -> None:
        self._submit("finish", EndGame())

    def invalidate(self, reason: str) -> None:
        try:
            self._record_intent(self.session, reason)
        except COLLECTION_ERRORS as error:
            self.failed.set()
            self.messages.put(f"Collection paused: could not record deletion intent: {error}")
        with self.lifecycle:
            self.generation += 1
            self.controls.put(("invalidate", reason))
            if self.closed.is_set():
                self.closed.clear()
                self.thread = Thread(
                    target=self._run, name="vision-data-discard", daemon=True,
                )
                self.thread.start()

    def close(self, *, wait: bool = False) -> None:
        self.stopped.set()
        if wait:
            self.thread.join(timeout=10)
            if self.thread.is_alive():
                raise TimeoutError("Vision writer has not finished closing.")

    def _read_intents(self) -> dict[str, str]:
        if not self.journal.exists():
            return {}
        value = json.loads(self.journal.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or not all(
            isinstance(key, str) and isinstance(reason, str)
            for key, reason in value.items()
        ):
            raise ValueError("Invalid pending-deletion journal.")
        return value

    def _write_intents(self, value: dict[str, str]) -> None:
        self.control_root.mkdir(parents=True, exist_ok=True)
        temporary = self.journal.with_suffix(".tmp")
        try:
            temporary.write_text(json.dumps(value), encoding="utf-8")
            temporary.replace(self.journal)
        finally:
            temporary.unlink(missing_ok=True)

    def _record_intent(self, session: str, reason: str) -> None:
        with self.journal_lock:
            value = self._read_intents()
            value[session] = reason
            self._write_intents(value)

    def _apply_deletions(self) -> None:
        with self.journal_lock:
            pending = self._read_intents()
        for session, reason in pending.items():
            self.dataset.discard(session_id=session, reason=reason)
        if pending:
            with self.journal_lock:
                remaining = self._read_intents()
                for session, reason in pending.items():
                    if remaining.get(session) == reason:
                        del remaining[session]
                if remaining:
                    self._write_intents(remaining)
                else:
                    self.journal.unlink(missing_ok=True)
            self.messages.put("Pending dataset deletions completed.")

    def _discard_session(self, reason: str) -> None:
        self._record_intent(self.session, reason)
        self._apply_deletions()
        self.messages.put(f"Discarded affected collection session: {reason}")
        self.session = uuid4().hex

    def _run(self) -> None:
        last_hand: bool | None = None
        sequence = 0
        try:
            self._apply_deletions()
            while True:
                while not self.controls.empty():
                    _, reason = self.controls.get_nowait()
                    last_hand = None
                    self._discard_session(reason)
                if self.stopped.is_set():
                    break
                try:
                    generation, kind, value = self.jobs.get(timeout=0.1)
                except Empty:
                    continue
                try:
                    if self.failed.is_set() or generation != self.generation:
                        continue
                    if kind == "accepted" and isinstance(value, Capture):
                        sequence += 1
                        samples = occupancy_samples(
                            value, self.session, sequence,
                            phase=self.phase, setup_id=self.setup_id,
                        )
                        if samples:
                            self.dataset.save(samples, self.quota_bytes)
                            self.messages.put(
                                f"Stored {len(samples)} occupancy sample(s). "
                                + self.dataset.summary()
                            )
                    elif kind == "hand" and isinstance(value, HandCapture):
                        if value.turns is not None and (
                            type(value.turns) is not int or value.turns not in range(4)
                        ):
                            raise ValueError("Invalid hand-capture orientation.")
                        if value.deduplicate and last_hand == value.crossing:
                            continue
                        captured_at = utc_now()
                        current = normalize_view(value.frame, value.grid)
                        edges = ring_coverage(current)
                        if min(edges.values()) < 0.99:
                            raise ValueError("Hand ring has less than 99% edge coverage.")
                        image, mask = current.ring()
                        images = {"current": image, "current_valid": mask}
                        metadata: dict[str, object] = {
                            "label_source": "deterministic-black-board-gate",
                            "label_strength": "weak", "captured_at": captured_at,
                            "ring_coverage": edges,
                            "transform": current.transform.tolist(),
                            "camera_grid": value.grid.tolist(),
                            "pixels_per_square": current.pixels_per_square,
                            "projector_state": value.projector_state,
                            "stillness_release": value.uncertain,
                            "collection_phase": self.phase, "setup_id": self.setup_id,
                            "quarter_turns": value.turns,
                        }
                        if value.model_probability is not None:
                            if not 0.0 <= value.model_probability <= 1.0:
                                raise ValueError("Invalid hand-model probability.")
                            metadata.update({
                                "hand_ai_probability": value.model_probability,
                                "edge_case_candidate": value.edge_case_candidate,
                            })
                        self.dataset.save([VisionSample(
                            "hand", "unknown" if value.uncertain else (
                                "crossing" if value.crossing else "clear"
                            ),
                            images, metadata, self.session,
                        )], self.quota_bytes)
                        if value.deduplicate:
                            last_hand = value.crossing
                        self.messages.put("Stored hand-gate transition for review.")
                    elif (
                        kind == "ai-occupancy"
                        and isinstance(value, AiOccupancyCapture)
                    ):
                        if (
                            len(value.probabilities) != 64
                            or value.turns not in range(4)
                            or not 0.0 < value.threshold < 1.0
                        ):
                            raise ValueError(
                                "Invalid Occupancy AI proposal capture."
                            )
                        view = normalize_view(value.frame, value.grid)
                        captured_at = utc_now()
                        samples: list[VisionSample] = []
                        for physical, probability in zip(
                            (
                                (row, column)
                                for row in range(8)
                                for column in range(8)
                            ),
                            value.probabilities,
                            strict=True,
                        ):
                            if not 0.0 <= probability <= 1.0:
                                raise ValueError(
                                    "Invalid Occupancy AI probability."
                                )
                            crop, valid = view.square(*physical)
                            logical = rotate_square(
                                physical[0],
                                physical[1],
                                (-value.turns) % 4,
                            )
                            samples.append(VisionSample(
                                "occupancy",
                                (
                                    "occupied"
                                    if probability >= value.threshold
                                    else "empty"
                                ),
                                {"crop": crop, "valid": valid},
                                {
                                    "schema_version": 1,
                                    "source": "occupancy-ai-proposal",
                                    "label_source": "occupancy-ai-proposal",
                                    "label_strength": "unreviewed-proposal",
                                    "captured_at": captured_at,
                                    "physical_square": list(physical),
                                    "algebraic_square": square_name(logical),
                                    "quarter_turns": value.turns,
                                    "valid_fraction": coverage(valid),
                                    "transform": view.transform.tolist(),
                                    "camera_grid": value.grid.tolist(),
                                    "pixels_per_square": view.pixels_per_square,
                                    "model_probability": probability,
                                    "model_threshold": value.threshold,
                                    "model_digest": value.model_digest,
                                    "projector_state": "black",
                                    "collection_phase": self.phase,
                                    "setup_id": self.setup_id,
                                    "full_position_snapshot": True,
                                },
                                self.session,
                            ))
                        self.dataset.save(samples, self.quota_bytes)
                        self.messages.put(
                            f"Stored {len(samples)} unreviewed Occupancy AI "
                            f"proposal(s). {self.dataset.summary()}"
                        )
                    elif kind == "demo" and isinstance(value, RecordedDemo):
                        if value.turns is not None and (
                            type(value.turns) is not int or value.turns not in range(4)
                        ):
                            raise ValueError("Invalid demonstration orientation.")
                        _, samples = demonstration_samples(value.frame, value.grid)
                        samples = [
                            replace(item, metadata={**item.metadata, "quarter_turns": value.turns})
                            for item in samples
                        ]
                        self.dataset.save(samples, self.quota_bytes)
                        self.messages.put(
                            f"Stored {len(samples)} demonstration-only samples. "
                            + self.dataset.summary()
                        )
                        self.stopped.set()
                    elif kind == "finish" and isinstance(value, EndGame):
                        last_hand = None
                    else:
                        raise ValueError("Invalid vision collection job.")
                finally:
                    self.jobs.task_done()
        except COLLECTION_ERRORS as error:
            self.failed.set()
            self.stopped.set()
            self.messages.put(
                f"Collection paused: {error}. Pending samples discarded; "
                "any recorded deletion intent must complete before training."
            )
        finally:
            pending = None
            while True:
                try:
                    self.jobs.get_nowait()
                    self.jobs.task_done()
                except Empty:
                    break
            with self.lifecycle:
                if not self.failed.is_set() and not self.controls.empty():
                    self.thread = Thread(
                        target=self._run, name="vision-data-discard", daemon=True,
                    )
                    self.thread.start()
                else:
                    self.closed.set()
