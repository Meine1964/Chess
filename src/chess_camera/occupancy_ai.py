"""Runtime contract for the non-authoritative occupancy model."""

import hashlib
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from .board_detector import ImageArray
from .vision_data import Mask

MODEL_SCHEMA_VERSION = 1
MODEL_INPUT_SIZE = 128
MODEL_CHANNELS = 4
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "models" / "occupancy-detection.onnx"
)


@dataclass(frozen=True)
class OccupancyMetrics:
    precision: float
    recall: float
    false_occupied_rate: float
    false_empty_rate: float
    balanced_accuracy: float


def prepare_occupancy_input(
    image: ImageArray,
    valid: Mask,
    *,
    size: int = MODEL_INPUT_SIZE,
) -> NDArray[np.float32]:
    if (
        image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or valid.dtype != np.uint8
        or valid.ndim != 2
        or image.shape[:2] != valid.shape
    ):
        raise ValueError(
            "Occupancy model input requires a matching uint8 BGR image "
            "and mask."
        )
    resized = cv2.resize(
        image,
        (size, size),
        interpolation=cv2.INTER_AREA,
    )
    resized_valid = cv2.resize(
        valid,
        (size, size),
        interpolation=cv2.INTER_NEAREST,
    )
    colour = resized.astype(np.float32) / 255.0
    mask = resized_valid.astype(np.float32) / 255.0
    return np.ascontiguousarray(
        np.concatenate((colour, mask[:, :, None]), axis=2)
        .transpose(2, 0, 1),
        dtype=np.float32,
    )


def occupancy_metrics(
    labels: list[int],
    probabilities: list[float],
    threshold: float,
) -> OccupancyMetrics:
    if len(labels) != len(probabilities) or not labels:
        raise ValueError(
            "Metrics require matching non-empty labels and probabilities."
        )
    if any(label not in (0, 1) for label in labels):
        raise ValueError("Binary labels must be zero or one.")
    predicted = [
        probability >= threshold for probability in probabilities
    ]
    true_positive = sum(
        label == 1 and prediction
        for label, prediction in zip(labels, predicted)
    )
    false_positive = sum(
        label == 0 and prediction
        for label, prediction in zip(labels, predicted)
    )
    true_negative = sum(
        label == 0 and not prediction
        for label, prediction in zip(labels, predicted)
    )
    false_negative = sum(
        label == 1 and not prediction
        for label, prediction in zip(labels, predicted)
    )
    recall = true_positive / max(1, true_positive + false_negative)
    specificity = true_negative / max(1, true_negative + false_positive)
    return OccupancyMetrics(
        precision=true_positive / max(1, true_positive + false_positive),
        recall=recall,
        false_occupied_rate=(
            false_positive / max(1, true_negative + false_positive)
        ),
        false_empty_rate=(
            false_negative / max(1, true_positive + false_negative)
        ),
        balanced_accuracy=(recall + specificity) / 2.0,
    )


def select_occupancy_threshold(
    labels: list[int],
    probabilities: list[float],
) -> tuple[float, OccupancyMetrics]:
    candidates = sorted({
        0.05,
        0.95,
        *(round(probability, 4) for probability in probabilities),
    })
    return max(
        (
            (
                threshold,
                occupancy_metrics(labels, probabilities, threshold),
            )
            for threshold in candidates
        ),
        key=lambda item: (
            item[1].balanced_accuracy,
            item[1].precision,
            item[0],
        ),
    )


def _choose_holdout(
    samples: list[tuple[str, str]],
    available_sessions: frozenset[str],
    target_count: float,
) -> frozenset[str]:
    total = len(samples)
    total_occupied = sum(label == "occupied" for _, label in samples)
    target_ratio = total_occupied / total
    best: tuple[float, tuple[str, ...]] | None = None
    sessions = sorted(available_sessions)
    for count in range(1, len(sessions)):
        for selected in combinations(sessions, count):
            selected_set = set(selected)
            rows = [
                label
                for session, label in samples
                if session in selected_set
            ]
            if not rows or len(set(rows)) < 2:
                continue
            score = (
                abs(len(rows) - target_count) / total
                + abs(rows.count("occupied") / len(rows) - target_ratio)
            )
            candidate = (score, selected)
            if best is None or candidate < best:
                best = candidate
    if best is None:
        raise ValueError("Could not create a class-complete session split.")
    return frozenset(best[1])


def choose_occupancy_session_splits(
    samples: list[tuple[str, str]],
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    sessions = frozenset(session for session, _ in samples)
    if len(sessions) < 3:
        raise ValueError(
            "Session-grouped training requires at least three sessions."
        )
    target_count = len(samples) * 0.20
    test_sessions = _choose_holdout(
        samples,
        sessions,
        target_count,
    )
    validation_sessions = _choose_holdout(
        samples,
        sessions - test_sessions,
        target_count,
    )
    training_sessions = sessions - validation_sessions - test_sessions
    training_labels = [
        label
        for session, label in samples
        if session in training_sessions
    ]
    if len(set(training_labels)) < 2:
        raise ValueError("Training split must contain both occupancy classes.")
    return training_sessions, validation_sessions, test_sessions


class OccupancyAiModel:
    def __init__(self, path: Path = DEFAULT_MODEL_PATH) -> None:
        metadata_path = path.with_suffix(".json")
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            model_bytes = path.read_bytes()
        except OSError as error:
            raise ValueError(
                f"Occupancy AI model is unavailable: {error}"
            ) from error
        if (
            not isinstance(metadata, dict)
            or metadata.get("schema_version") != MODEL_SCHEMA_VERSION
            or metadata.get("input_size") != MODEL_INPUT_SIZE
            or metadata.get("input_channels") != MODEL_CHANNELS
        ):
            raise ValueError("Occupancy AI model metadata is incompatible.")
        threshold = metadata.get("threshold")
        digest = metadata.get("onnx_sha256")
        if (
            not isinstance(threshold, (int, float))
            or not 0.0 < threshold < 1.0
            or digest != hashlib.sha256(model_bytes).hexdigest()
        ):
            raise ValueError("Occupancy AI model metadata is invalid.")
        try:
            self._network = cv2.dnn.readNetFromONNX(str(path))
        except cv2.error as error:
            raise ValueError(
                f"Occupancy AI model could not be loaded: {error}"
            ) from error
        self.threshold = float(threshold)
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
                f"Occupancy AI inference failed: {error}"
            ) from error
        logits = np.asarray(output, dtype=np.float32).reshape(-1)
        if len(logits) != len(samples):
            raise ValueError(
                "Occupancy AI returned an unexpected batch size."
            )
        return (
            1.0
            / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        ).astype(float).tolist()
