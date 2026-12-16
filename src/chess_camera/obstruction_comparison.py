"""Shadow recording and independent review of gameplay obstruction."""

import hashlib
import json
import re
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from math import ceil, isfinite
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Literal, Sequence

import cv2

from .board_detector import FloatArray, ImageArray
from .obstruction_ai import (
    OBSTRUCTION_MAX_OBSERVATION_GAP_MS,
    ObstructionAiModel,
    ObstructionClearGate,
    ObstructionDecision,
)
from .whole_board_data import canonical_board_image

ReviewLabel = Literal["clear", "obstructed", "uncertain"]


@dataclass(frozen=True)
class ComparisonFrame:
    number: int
    image: str
    offset_ms: float
    edge_blocking: bool
    ai_decision: ObstructionDecision
    processing_ms: float

    def follows(self, previous: "ComparisonFrame") -> bool:
        return (
            self.number == previous.number + 1
            and self.offset_ms - previous.offset_ms <= OBSTRUCTION_MAX_OBSERVATION_GAP_MS
        )


def _nonnegative_number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expected a numeric comparison measurement.")
    if not isfinite(value) or value < 0:
        raise ValueError("Comparison measurements must be finite and nonnegative.")
    return float(value)


def _read_frame(row: object) -> ComparisonFrame:
    if not isinstance(row, dict):
        raise ValueError("Invalid comparison frame.")
    image = row.get("image")
    blocking = row.get("edge_blocking")
    decision = row.get("ai_decision")
    if (
        not isinstance(image, str) or re.fullmatch(r"[0-9]{4,}\.png", image) is None
        or not isinstance(blocking, bool)
        or decision not in ("clear", "obstructed", "unknown")
    ):
        raise ValueError("Invalid comparison image name or detector decision.")
    return ComparisonFrame(
        int(image[:-4]), image, _nonnegative_number(row.get("offset_ms")), blocking,
        decision, _nonnegative_number(row.get("processing_ms")),
    )


def _review_label(value: object) -> ReviewLabel | None:
    if value is None:
        return None
    if value == "clear":
        return "clear"
    if value == "obstructed":
        return "obstructed"
    if value == "uncertain":
        return "uncertain"
    raise ValueError("Invalid obstruction review label.")


@dataclass(frozen=True)
class ComparisonClip:
    directory: Path
    digest: str
    model_digest: str
    frames: tuple[ComparisonFrame, ...]

    @classmethod
    def load(cls, manifest: Path) -> "ComparisonClip":
        data = manifest.read_bytes()
        document = json.loads(data)
        if not isinstance(document, dict) or document.get("schema_version") != 1:
            raise ValueError("Unsupported obstruction comparison format.")
        rows = document.get("frames")
        model = document.get("model_digest")
        if not isinstance(rows, list) or not rows or not isinstance(model, str) or not model:
            raise ValueError("Comparison must contain frames and a model digest.")
        directory = manifest.resolve().parent
        frames = tuple(_read_frame(row) for row in rows)
        if any(b.number <= a.number or b.offset_ms <= a.offset_ms for a, b in zip(frames, frames[1:])):
            raise ValueError("Comparison frames must be in increasing capture order.")
        for frame in frames:
            image = directory / frame.image
            if image.resolve().parent != directory or not image.is_file():
                raise ValueError(f"Comparison image is missing or outside the clip: {frame.image}")
        return cls(directory, hashlib.sha256(data).hexdigest(), model, frames)

    def load_review(self) -> list[ReviewLabel | None]:
        try:
            document = json.loads((self.directory / "review.json").read_bytes())
        except FileNotFoundError:
            return [None] * len(self.frames)
        if not isinstance(document, dict) or document.get("schema_version") != 1:
            raise ValueError("Unsupported obstruction review format.")
        if document.get("manifest_sha256") != self.digest:
            raise ValueError("This review does not match the comparison manifest.")
        labels = document.get("labels")
        if not isinstance(labels, list) or len(labels) != len(self.frames):
            raise ValueError("The review does not have one label per recorded frame.")
        return [_review_label(label) for label in labels]

    def save_review(self, labels: Sequence[ReviewLabel | None]) -> None:
        if len(labels) != len(self.frames):
            raise ValueError("The review does not have one label per recorded frame.")
        _publish_json(self.directory / "review.json", {
            "schema_version": 1,
            "manifest_sha256": self.digest,
            "labels": list(labels),
        })


@dataclass(frozen=True)
class GateScore:
    premature_clear_frames: int
    false_block_ms: float
    reopen_delays_ms: tuple[float, ...]
    withdrawals_without_reopen: int


@dataclass(frozen=True)
class ComparisonScore:
    clear_frames: int
    obstructed_frames: int
    uncertain_frames: int
    unreviewed_frames: int
    assessed_clear_ms: float
    ai_processing_p95_ms: float
    edge: GateScore
    ai: GateScore


def _score_gate(
    frames: Sequence[ComparisonFrame],
    labels: Sequence[ReviewLabel | None],
    blocking: Sequence[bool],
) -> GateScore:
    premature = 0
    false_block_ms = 0.0
    reopen_delays: list[float] = []
    withdrawals = 0
    withdrawal_at: float | None = None
    for index, (frame, label, blocked) in enumerate(zip(frames, labels, blocking, strict=True)):
        if label == "obstructed" and not blocked:
            premature += 1
        if label != "clear" or not index or not frame.follows(frames[index - 1]):
            withdrawal_at = None
        elif labels[index - 1] == "obstructed":
            withdrawal_at = frame.offset_ms
            withdrawals += 1
        elif labels[index - 1] == "clear" and blocking[index - 1]:
            false_block_ms += frame.offset_ms - frames[index - 1].offset_ms
        if not blocked and withdrawal_at is not None:
            reopen_delays.append(frame.offset_ms - withdrawal_at)
            withdrawal_at = None
    return GateScore(premature, false_block_ms, tuple(reopen_delays), withdrawals - len(reopen_delays))


def score_comparison(clip: ComparisonClip, labels: Sequence[ReviewLabel | None]) -> ComparisonScore:
    frames = clip.frames
    if len(labels) != len(frames):
        raise ValueError("The review does not have one label per recorded frame.")
    ai_blocking: list[bool] = []
    gate = ObstructionClearGate()
    assessed_clear_ms = 0.0
    for index, frame in enumerate(frames):
        contiguous = index > 0 and frame.follows(frames[index - 1])
        if not contiguous:
            gate.reset()
        ai_blocking.append(
            gate.observe(
                frame.ai_decision,
                observed_at=frame.offset_ms / 1000,
            )
        )
        if contiguous and labels[index - 1] == labels[index] == "clear":
            assessed_clear_ms += frame.offset_ms - frames[index - 1].offset_ms
    processing = sorted(frame.processing_ms for frame in frames)
    return ComparisonScore(
        labels.count("clear"), labels.count("obstructed"), labels.count("uncertain"),
        labels.count(None), assessed_clear_ms, processing[ceil(len(processing) * 0.95) - 1],
        _score_gate(frames, labels, [frame.edge_blocking for frame in frames]),
        _score_gate(frames, labels, ai_blocking),
    )


def describe_comparison(clip: ComparisonClip, score: ComparisonScore) -> str:
    def describe_gate(name: str, gate: GateScore) -> str:
        premature = (
            f"{gate.premature_clear_frames}/{score.obstructed_frames}"
            if score.obstructed_frames else "not measured"
        )
        false_block = (
            f"{gate.false_block_ms / 1000:.2f} / {score.assessed_clear_ms / 1000:.2f} s"
            if score.assessed_clear_ms else "not measured"
        )
        delays = gate.reopen_delays_ms
        delay = f"{median(delays):.0f} / {max(delays):.0f} ms" if delays else "not measured"
        return (
            f"{name}\nPremature clear frames: {premature}\n"
            f"False-block time / assessed clear time: {false_block}\n"
            f"Reopening delay (median / max): {delay}\n"
            f"Withdrawals: {len(delays)} measured, {gate.withdrawals_without_reopen} without observed reopening"
        )

    return (
        f"One clip · AI model {clip.model_digest[:12]}\n"
        f"Frames: {score.clear_frames} clear, {score.obstructed_frames} obstructed, "
        f"{score.uncertain_frames} uncertain, {score.unreviewed_frames} unreviewed\n\n"
        f"{describe_gate('Live board-edge gate', score.edge)}\n\n"
        f"{describe_gate('Replayed AI gate (three clear frames to open)', score.ai)}\n\n"
        f"AI processing p95: {score.ai_processing_p95_ms:.1f} ms (not reopening delay)"
    )


def _publish_json(path: Path, document: dict[str, object]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=2), encoding="utf-8")
    temporary.replace(path)


class ObstructionComparison:
    duration_seconds = 10
    _max_pending_frames = 4

    def __init__(self, directory: Path, model: ObstructionAiModel, started: float) -> None:
        directory.mkdir()
        self.directory = directory
        self.deadline = started + self.duration_seconds
        self._started = started
        self._model = model
        self._writer = ThreadPoolExecutor(max_workers=1)
        self._pending: deque[Future[dict[str, object]]] = deque()
        self._rows: list[dict[str, object]] = []
        self._observations = 0
        self._dropped = 0

    def observe(
        self, frame: ImageArray, grid: FloatArray, turns: int, blocking: bool, now: float,
    ) -> None:
        if now >= self.deadline:
            return
        self._collect_completed()
        self._observations += 1
        if len(self._pending) >= self._max_pending_frames:
            self._dropped += 1
            return
        self._pending.append(self._writer.submit(
            self._record, self._observations, frame, grid.copy(), turns, blocking, now,
        ))

    def _record(
        self, number: int, frame: ImageArray, grid: FloatArray,
        turns: int, blocking: bool, now: float,
    ) -> dict[str, object]:
        started = perf_counter()
        canonical = canonical_board_image(frame, grid, turns)
        probability = self._model.predict(canonical)
        decision = self._model.classify(probability)
        processing_ms = (perf_counter() - started) * 1000
        name = f"{number:04d}.png"
        if not cv2.imwrite(str(self.directory / name), canonical):
            raise OSError(f"Could not write comparison image {name}.")
        return {
            "image": name,
            "offset_ms": round((now - self._started) * 1000, 3),
            "edge_blocking": blocking,
            "ai_probability": probability,
            "ai_decision": decision,
            "processing_ms": round(processing_ms, 3),
        }

    def _collect_completed(self) -> None:
        while self._pending and self._pending[0].done():
            self._rows.append(self._pending.popleft().result())

    def finish_if_ready(self, now: float) -> bool:
        self._collect_completed()
        if now < self.deadline or self._pending:
            return False
        if not self._rows:
            raise ValueError("No eligible camera frames were observed.")
        _publish_json(self.directory / "comparison.json", {
            "schema_version": 1,
            "model_digest": self._model.model_digest,
            "threshold": self._model.threshold,
            "uncertainty": self._model.uncertainty,
            "dropped_observations": self._dropped,
            "frames": self._rows,
        })
        return True

    def close(self, *, wait: bool = False) -> None:
        self._writer.shutdown(wait=wait, cancel_futures=True)
