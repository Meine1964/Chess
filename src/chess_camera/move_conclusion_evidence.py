"""Bounded Offline evidence for comparing per-frame move conclusions."""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from os import environ
from pathlib import Path
import shutil
from sys import platform
from threading import Lock
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
from numpy.typing import NDArray

from .legal_game import LegalGame, PromotionPiece
from .obstruction_ai import ObstructionGateStatus, ObstructionResult
from .reference_move_tracker import ReferenceMoveTracker, ReferenceTrackerUpdate
from .whole_board_data import canonical_board_image

ImageArray = NDArray[np.uint8]
FloatArray = NDArray[np.float32]

_MAXIMUM_FRAMES = 6
_MAXIMUM_RECORDS = 100
_MAXIMUM_PENDING_WRITES = 4


def move_conclusion_evidence_path() -> Path:
    if platform == "win32":
        root = Path(
            environ.get("LOCALAPPDATA")
            or Path.home() / "AppData" / "Local"
        )
    elif platform == "darwin":
        root = Path.home() / "Library" / "Application Support"
    else:
        root = Path(
            environ.get("XDG_DATA_HOME")
            or Path.home() / ".local" / "share"
        )
    return (
        root
        / "ChessProject"
        / "ChessCamera"
        / "move-conclusion-evidence-v1"
    )


@dataclass(frozen=True)
class _Observation:
    image: ImageArray
    probability: float
    clear_count: int
    clear_duration_ms: float
    observation_gap_ms: float | None
    gate_blocking: bool


@dataclass(frozen=True)
class MoveConclusion:
    observation: int
    state: str
    uci: str | None
    agrees_with_accepted: bool | None


@dataclass(frozen=True)
class MoveConclusionReport:
    outcome: str
    reason: str | None
    accepted_uci: str | None
    live_uci_history: tuple[str, ...]
    conclusions: tuple[MoveConclusion, ...]
    stable_from_observation: int | None


class OfflineMoveConclusionEvidence:
    def __init__(
        self,
        root: Path | None = None,
        *,
        maximum_frames: int = _MAXIMUM_FRAMES,
        maximum_records: int = _MAXIMUM_RECORDS,
    ) -> None:
        if maximum_frames < 1:
            raise ValueError("Maximum evidence frames must be positive.")
        if maximum_records < 1:
            raise ValueError("Maximum evidence records must be positive.")
        self.root = root if root is not None else move_conclusion_evidence_path()
        self._observations: deque[_Observation] = deque(maxlen=maximum_frames)
        self._maximum_records = maximum_records
        self._executor: ThreadPoolExecutor | None = None
        self._pending: list[Future[None]] = []
        self._error: str | None = None
        self._error_lock = Lock()
        self._context: (
            tuple[ImageArray, FloatArray, int, str, str] | None
        ) = None
        self._clear_run_active = False
        self._live_uci_history: list[str] = []
        self._tracker_states: set[str] = set()

    def observe(
        self,
        frame: ImageArray,
        result: ObstructionResult,
        status: ObstructionGateStatus,
    ) -> None:
        self._collect_completed_writes()
        if result.decision != "clear":
            self._clear_run_active = False
            return
        if not self._clear_run_active:
            self._observations.clear()
            self._clear_run_active = True
        self._observations.append(
            _Observation(
                frame.copy(),
                result.probability,
                status.clear_count,
                status.clear_duration_ms,
                status.observation_gap_ms,
                status.blocking,
            )
        )

    def discard(self) -> None:
        self._observations.clear()
        self._context = None
        self._clear_run_active = False
        self._live_uci_history.clear()
        self._tracker_states.clear()

    def set_context(
        self,
        *,
        reference: ImageArray,
        camera_grid: FloatArray,
        board_quarter_turns: int,
        fen: str,
        model_digest: str,
    ) -> None:
        context = self._context
        if context is not None and context[3] == fen:
            return
        if context is not None:
            self.flush_unresolved("observation-context-changed")
        self._context = (
            reference.copy(),
            camera_grid.copy(),
            board_quarter_turns,
            fen,
            model_digest,
        )

    def replace_context(
        self,
        *,
        reference: ImageArray,
        camera_grid: FloatArray,
        board_quarter_turns: int,
        fen: str,
        model_digest: str,
    ) -> None:
        self._context = (
            reference.copy(),
            camera_grid.copy(),
            board_quarter_turns,
            fen,
            model_digest,
        )

    def tracker_update(self, update: ReferenceTrackerUpdate) -> None:
        self._tracker_states.add(update.state)
        proposed = (
            None
            if update.decision_details is None
            else update.decision_details.get("uci")
        )
        if (
            isinstance(proposed, str)
            and (
                not self._live_uci_history
                or self._live_uci_history[-1] != proposed
            )
        ):
            self._live_uci_history.append(proposed)

    def accept(
        self,
        *,
        accepted_uci: str,
        post_move_occupied_squares: frozenset[tuple[int, int]],
    ) -> bool:
        return self._submit(
            outcome="accepted",
            reason=None,
            accepted_uci=accepted_uci,
            post_move_occupied_squares=post_move_occupied_squares,
        )

    def flush_unresolved(self, reason: str) -> bool:
        if not self._tracker_states.intersection(
            {
                "ambiguous",
                "candidate",
                "pending-capture",
                "pending-castling",
                "pending-en-passant",
                "waiting-for-clear",
                "accepted",
            }
        ):
            self.discard()
            return False
        return self._submit(
            outcome="unresolved",
            reason=reason,
            accepted_uci=None,
            post_move_occupied_squares=None,
        )

    def _submit(
        self,
        *,
        outcome: str,
        reason: str | None,
        accepted_uci: str | None,
        post_move_occupied_squares: frozenset[tuple[int, int]] | None,
    ) -> bool:
        self._collect_completed_writes()
        observations = tuple(self._observations)
        context = self._context
        live_uci_history = tuple(self._live_uci_history)
        self.discard()
        if not observations or context is None:
            return False
        if len(self._pending) >= _MAXIMUM_PENDING_WRITES:
            self._set_error(
                "Move-conclusion evidence skipped because its writer queue is full."
            )
            return False
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="move-conclusion-evidence",
            )
        future = self._executor.submit(
            self._write_record,
            context[0],
            context[1],
            context[2],
            context[3],
            context[4],
            outcome,
            reason,
            accepted_uci,
            post_move_occupied_squares,
            live_uci_history,
            observations,
        )
        self._pending.append(future)
        return True

    def take_error(self) -> str | None:
        self._collect_completed_writes()
        with self._error_lock:
            error = self._error
            self._error = None
        return error

    def close(self) -> None:
        executor = self._executor
        if executor is None:
            return
        executor.shutdown(wait=True)
        for future in self._pending:
            try:
                future.result()
            except (OSError, ValueError, cv2.error) as error:
                self._set_error(str(error))
        self._pending.clear()
        self._executor = None

    def _collect_completed_writes(self) -> None:
        pending: list[Future[None]] = []
        for future in self._pending:
            if not future.done():
                pending.append(future)
                continue
            try:
                future.result()
            except (OSError, ValueError, cv2.error) as error:
                self._set_error(str(error))
        self._pending = pending

    def _set_error(self, message: str) -> None:
        with self._error_lock:
            self._error = message

    def _write_record(
        self,
        reference: ImageArray,
        camera_grid: FloatArray,
        board_quarter_turns: int,
        fen: str,
        model_digest: str,
        outcome: str,
        reason: str | None,
        accepted_uci: str | None,
        post_move_occupied_squares: frozenset[tuple[int, int]] | None,
        live_uci_history: tuple[str, ...],
        observations: tuple[_Observation, ...],
    ) -> None:
        record_id = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            + "-"
            + uuid4().hex[:8]
        )
        temporary = self.root / f".{record_id}.tmp"
        final = self.root / record_id
        try:
            temporary.mkdir(parents=True)
            _write_png(temporary / "reference.png", reference)
            frame_details: list[dict[str, object]] = []
            for index, observation in enumerate(observations, start=1):
                canonical = canonical_board_image(
                    observation.image,
                    camera_grid,
                    board_quarter_turns,
                    pixels_per_square=reference.shape[0] // 8,
                )
                filename = f"observation-{index:02d}.png"
                _write_png(temporary / filename, canonical)
                frame_details.append(
                    {
                        "observation": index,
                        "image": filename,
                        "probability": round(observation.probability, 6),
                        "gate_clear_count": observation.clear_count,
                        "gate_clear_duration_ms": round(
                            observation.clear_duration_ms,
                            3,
                        ),
                        "gate_observation_gap_ms": (
                            None
                            if observation.observation_gap_ms is None
                            else round(observation.observation_gap_ms, 3)
                        ),
                        "gate_blocking": observation.gate_blocking,
                    }
                )
            manifest: dict[str, Any] = {
                "schema_version": 1,
                "recorded_at": datetime.now(timezone.utc).isoformat(),
                "outcome": outcome,
                "reason": reason,
                "accepted_uci": accepted_uci,
                "pre_move_fen": fen,
                "post_move_occupied_squares": (
                    None
                    if post_move_occupied_squares is None
                    else [
                        [row, column]
                        for row, column in sorted(post_move_occupied_squares)
                    ]
                ),
                "live_uci_history": list(live_uci_history),
                "model_digest": model_digest,
                "board_quarter_turns": board_quarter_turns,
                "camera_grid": camera_grid.tolist(),
                "reference_image": "reference.png",
                "observation_format": "canonical-12x12",
                "observations": frame_details,
            }
            (temporary / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            temporary.replace(final)
            self._trim_records()
        except (OSError, ValueError, cv2.error) as error:
            if temporary.exists():
                shutil.rmtree(temporary)
            raise OSError(
                f"Could not write move-conclusion evidence: {error}"
            ) from error

    def _trim_records(self) -> None:
        records = sorted(
            path
            for path in self.root.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        )
        for obsolete in records[:-self._maximum_records]:
            shutil.rmtree(obsolete)


def analyze_move_conclusion_record(record: Path) -> MoveConclusionReport:
    try:
        manifest = json.loads(
            (record / "manifest.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read move evidence manifest: {error}") from error
    outcome = str(manifest.get("outcome", "accepted"))
    reason_value = manifest.get("reason")
    reason = reason_value if isinstance(reason_value, str) else None
    accepted_value = manifest.get("accepted_uci")
    accepted_uci = (
        accepted_value if isinstance(accepted_value, str) else None
    )
    game = LegalGame(str(manifest["pre_move_fen"]))
    live_history_value = manifest.get("live_uci_history", [])
    live_uci_history = tuple(
        value
        for value in live_history_value
        if isinstance(value, str)
    ) if isinstance(live_history_value, list) else ()
    reference = _read_png(record / str(manifest["reference_image"]))
    size = reference.shape[0]
    pixels_per_square = size // 8
    margin = 2 * pixels_per_square
    source_clearance = 8
    reference_padding = margin + source_clearance
    reference_canvas = np.asarray(
        cv2.copyMakeBorder(
            reference,
            reference_padding,
            reference_padding,
            reference_padding,
            reference_padding,
            cv2.BORDER_REPLICATE,
        ),
        dtype=np.uint8,
    )
    coordinates = np.linspace(
        reference_padding,
        reference_padding + size,
        9,
        dtype=np.float32,
    )
    camera_grid = np.stack(
        np.meshgrid(coordinates, coordinates),
        axis=2,
    )
    conclusions: list[MoveConclusion] = []
    occupied_value = manifest.get("post_move_occupied_squares")
    settled_occupied_squares = (
        None
        if not isinstance(occupied_value, list)
        else frozenset(
            (int(square[0]), int(square[1]))
            for square in occupied_value
            if isinstance(square, list) and len(square) == 2
        )
    )
    if settled_occupied_squares is None and accepted_uci is not None:
        settled_occupied_squares = _accepted_occupied_squares(
            str(manifest["pre_move_fen"]),
            accepted_uci,
        )
    for details in manifest["observations"]:
        tracker = ReferenceMoveTracker(
            canonical_size=size,
            settled_observations=1,
            candidate_observations=1,
        )
        tracker.set_reference(reference_canvas, camera_grid, 0)
        frame = _read_png(record / str(details["image"]))
        if manifest.get("observation_format") == "canonical-12x12":
            frame = np.asarray(
                cv2.copyMakeBorder(
                    frame,
                    source_clearance,
                    source_clearance,
                    source_clearance,
                    source_clearance,
                    cv2.BORDER_REPLICATE,
                ),
                dtype=np.uint8,
            )
        else:
            frame = np.asarray(
                cv2.copyMakeBorder(
                    frame,
                    reference_padding,
                    reference_padding,
                    reference_padding,
                    reference_padding,
                    cv2.BORDER_REPLICATE,
                ),
                dtype=np.uint8,
            )
        update = tracker.observe(
            frame,
            camera_grid,
            0,
            game.position,
            game.physical_move_signatures,
            required_signature=None,
            compound_signatures=(),
            allow_destination_inference=True,
            settled_occupied_squares=settled_occupied_squares,
        )
        decision_uci = (
            None
            if update.decision_details is None
            else update.decision_details.get("uci")
        )
        uci = decision_uci if isinstance(decision_uci, str) else None
        conclusions.append(
            MoveConclusion(
                int(details["observation"]),
                update.state,
                uci,
                None if accepted_uci is None else uci == accepted_uci,
            )
        )
    stable_from = None
    if accepted_uci is not None:
        for index, conclusion in enumerate(conclusions):
            if all(
                later.uci == accepted_uci
                for later in conclusions[index:]
            ):
                stable_from = conclusion.observation
                break
    return MoveConclusionReport(
        outcome,
        reason,
        accepted_uci,
        live_uci_history,
        tuple(conclusions),
        stable_from,
    )


def _accepted_occupied_squares(
    fen: str,
    uci: str,
) -> frozenset[tuple[int, int]] | None:
    if len(uci) not in (4, 5):
        return None
    try:
        source = (8 - int(uci[1]), ord(uci[0]) - ord("a"))
        destination = (8 - int(uci[3]), ord(uci[2]) - ord("a"))
    except (ValueError, IndexError):
        return None
    promotions: dict[str, PromotionPiece] = {
        "q": "q",
        "r": "r",
        "b": "b",
        "n": "n",
    }
    promotion = None if len(uci) == 4 else promotions.get(uci[4])
    if len(uci) == 5 and promotion is None:
        return None
    try:
        result = LegalGame(fen).apply_move(
            source,
            destination,
            promotion,
        )
    except ValueError:
        return None
    return frozenset(result.position)


def _write_png(path: Path, image: ImageArray) -> None:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Move evidence images must be BGR colour images.")
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}.")


def _read_png(path: Path) -> ImageArray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read move evidence image {path}.")
    return np.asarray(image, dtype=np.uint8)
