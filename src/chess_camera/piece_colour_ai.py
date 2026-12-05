"""Runtime and evaluation contract for the piece-colour model."""

import hashlib
import json
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, Sequence

import cv2
import numpy as np

from .board_detector import FloatArray, ImageArray
from .chess_position import Square
from .occupancy_ai import (
    MODEL_CHANNELS,
    MODEL_INPUT_SIZE,
    choose_occupancy_session_splits,
    prepare_occupancy_input,
)
from .vision_data import Mask, normalize_view

MODEL_SCHEMA_VERSION = 1
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "models" / "piece-colour.onnx"
)
PieceColourAiLabel = Literal["white", "black", "uncertain"]
PieceColorLabel = Literal["empty", "white", "black", "uncertain"]


@dataclass(frozen=True)
class PieceColorClassification:
    label: PieceColorLabel
    distance: float
    margin: float


class PieceColourPredictor(Protocol):
    def predict_batch(
        self,
        samples: Sequence[tuple[ImageArray, Mask]],
    ) -> list[float]: ...

    def classify(self, probability: float) -> PieceColourAiLabel: ...


@dataclass(frozen=True)
class PieceColourMetrics:
    white_recall: float
    black_recall: float
    balanced_accuracy: float
    classified_accuracy: float
    coverage: float


def piece_colour_metrics(
    labels: list[int],
    probabilities: list[float],
    confidence_threshold: float,
) -> PieceColourMetrics:
    if len(labels) != len(probabilities) or not labels:
        raise ValueError("Metrics require matching non-empty inputs.")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("Piece-colour labels must be zero or one.")
    if not 0.5 < confidence_threshold < 1.0:
        raise ValueError("Confidence threshold must be between 0.5 and 1.")
    predictions: list[int | None] = [
        1 if probability >= confidence_threshold else (
            0 if probability <= 1.0 - confidence_threshold else None
        )
        for probability in probabilities
    ]
    white_total = max(1, labels.count(1))
    black_total = max(1, labels.count(0))
    white_recall = sum(
        label == prediction == 1
        for label, prediction in zip(labels, predictions)
    ) / white_total
    black_recall = sum(
        label == prediction == 0
        for label, prediction in zip(labels, predictions)
    ) / black_total
    classified = [
        (label, prediction)
        for label, prediction in zip(labels, predictions)
        if prediction is not None
    ]
    return PieceColourMetrics(
        white_recall=white_recall,
        black_recall=black_recall,
        balanced_accuracy=(white_recall + black_recall) / 2.0,
        classified_accuracy=(
            sum(label == prediction for label, prediction in classified)
            / max(1, len(classified))
        ),
        coverage=len(classified) / len(labels),
    )


def select_piece_colour_threshold(
    labels: list[int],
    probabilities: list[float],
) -> tuple[float, PieceColourMetrics]:
    rounded = {
        round(max(probability, 1.0 - probability), 4)
        for probability in probabilities
    }
    candidates = sorted({
        0.51,
        0.95,
        *(value for value in rounded if 0.5 < value < 1.0),
    })
    return max(
        (
            (
                threshold,
                piece_colour_metrics(labels, probabilities, threshold),
            )
            for threshold in candidates
        ),
        key=lambda item: (
            item[1].balanced_accuracy,
            item[1].classified_accuracy,
            item[1].coverage,
            -item[0],
        ),
    )


def choose_piece_colour_session_splits(
    samples: list[tuple[str, str]],
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    mapped = [
        (session, "occupied" if label == "white" else "empty")
        for session, label in samples
        if label in ("white", "black")
    ]
    if len(mapped) != len(samples):
        raise ValueError("Piece-colour splits require white/black labels.")
    return choose_occupancy_session_splits(mapped)


class PieceColourAiModel:
    def __init__(self, path: Path = DEFAULT_MODEL_PATH) -> None:
        metadata_path = path.with_suffix(".json")
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            model_bytes = path.read_bytes()
        except OSError as error:
            raise ValueError(
                f"Piece-colour AI model is unavailable: {error}"
            ) from error
        threshold = metadata.get("confidence_threshold")
        digest = metadata.get("onnx_sha256")
        if (
            not isinstance(metadata, dict)
            or metadata.get("schema_version") != MODEL_SCHEMA_VERSION
            or metadata.get("input_size") != MODEL_INPUT_SIZE
            or metadata.get("input_channels") != MODEL_CHANNELS
            or not isinstance(threshold, (int, float))
            or not 0.5 < threshold < 1.0
            or digest != hashlib.sha256(model_bytes).hexdigest()
        ):
            raise ValueError("Piece-colour AI model metadata is invalid.")
        try:
            self._network = cv2.dnn.readNetFromONNX(str(path))
        except cv2.error as error:
            raise ValueError(
                f"Piece-colour AI model could not be loaded: {error}"
            ) from error
        self.confidence_threshold = float(threshold)
        self.model_digest = str(digest)

    def predict_batch(
        self,
        samples: Sequence[tuple[ImageArray, Mask]],
    ) -> list[float]:
        if not samples:
            return []
        tensor = np.stack([
            prepare_occupancy_input(image, valid)
            for image, valid in samples
        ])
        self._network.setInput(tensor)
        try:
            output = self._network.forward()
        except cv2.error as error:
            raise ValueError(
                f"Piece-colour AI inference failed: {error}"
            ) from error
        logits = np.asarray(output, dtype=np.float32).reshape(-1)
        if len(logits) != len(samples):
            raise ValueError(
                "Piece-colour AI returned an unexpected batch size."
            )
        return (
            1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        ).astype(float).tolist()

    def classify(self, probability: float) -> PieceColourAiLabel:
        if not 0.0 <= probability <= 1.0:
            raise ValueError("Piece-colour probability must be between 0 and 1.")
        if probability >= self.confidence_threshold:
            return "white"
        if probability <= 1.0 - self.confidence_threshold:
            return "black"
        return "uncertain"


def classify_piece_colours(
    model: PieceColourPredictor,
    frame: ImageArray,
    camera_grid: FloatArray,
    ui_quarter_turns: int,
    occupied_squares: Collection[Square] | None,
) -> dict[Square, PieceColorClassification]:
    if ui_quarter_turns not in (0, 1, 2, 3):
        raise ValueError("Board orientation must be a quarter-turn count.")
    if occupied_squares is None:
        return {
            (row, column): PieceColorClassification(
                "uncertain",
                float("inf"),
                0.0,
            )
            for row in range(8)
            for column in range(8)
        }
    occupied = frozenset(occupied_squares)
    view = normalize_view(frame, camera_grid)
    ordered = tuple(sorted(occupied))
    physical_squares = tuple(
        _rotate_square(row, column, ui_quarter_turns)
        for row, column in ordered
    )
    probabilities = model.predict_batch([
        view.square(row, column) for row, column in physical_squares
    ])
    if len(probabilities) != len(ordered):
        raise ValueError(
            "Piece-colour AI returned an unexpected batch size."
        )
    classified = {
        square: _piece_color_classification(model, probability)
        for square, probability in zip(ordered, probabilities)
    }
    return {
        (row, column): classified.get(
            (row, column),
            PieceColorClassification("empty", 0.0, 1.0),
        )
        for row in range(8)
        for column in range(8)
    }


def _piece_color_classification(
    model: PieceColourPredictor,
    probability: float,
) -> PieceColorClassification:
    confidence = max(probability, 1.0 - probability)
    return PieceColorClassification(
        model.classify(probability),
        1.0 - confidence,
        abs(probability - 0.5) * 2.0,
    )


def _rotate_square(
    row: int,
    column: int,
    clockwise_quarter_turns: int,
) -> Square:
    for _turn in range(clockwise_quarter_turns % 4):
        row, column = column, 7 - row
    return row, column
