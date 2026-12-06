"""Runtime contract for the non-authoritative occupancy model."""

import hashlib
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from .board_detector import FloatArray, ImageArray
from .occupancy import OccupancyResult, OccupancyUpdate
from .vision_data import Mask, normalize_view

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
    available_groups: frozenset[str],
    target_count: float,
) -> frozenset[str]:
    total = len(samples)
    total_occupied = sum(label == "occupied" for _, label in samples)
    target_ratio = total_occupied / total
    summaries = {
        group: (
            sum(row_group == group for row_group, _label in samples),
            sum(
                row_group == group and label == "occupied"
                for row_group, label in samples
            ),
        )
        for group in sorted(available_groups)
    }
    beam: dict[tuple[int, int], tuple[str, ...]] = {(0, 0): ()}
    for group, (group_total, group_occupied) in summaries.items():
        expanded = dict(beam)
        for (count, occupied), selected in beam.items():
            key = (
                count + group_total,
                occupied + group_occupied,
            )
            candidate = (*selected, group)
            previous = expanded.get(key)
            if previous is None or candidate < previous:
                expanded[key] = candidate
        if len(expanded) > 4096:
            beam = dict(sorted(
                expanded.items(),
                key=lambda item: (
                    abs(item[0][0] - target_count) / total,
                    (
                        abs(item[0][1] / item[0][0] - target_ratio)
                        if item[0][0]
                        else 1.0
                    ),
                    item[1],
                ),
            )[:4096])
        else:
            beam = expanded
    candidates = [
        (
            (
                abs(count - target_count) / total
                + abs(occupied / count - target_ratio)
            ),
            selected,
        )
        for (count, occupied), selected in beam.items()
        if occupied > 0 and count - occupied > 0
    ]
    if not candidates:
        raise ValueError("Could not create a class-complete capture-day split.")
    return frozenset(min(candidates)[1])


def choose_occupancy_validation_groups(
    samples: list[tuple[str, str]],
    target_count: float,
) -> frozenset[str]:
    groups = frozenset(group for group, _ in samples)
    if len(groups) < 2:
        raise ValueError(
            "A fixed validation benchmark requires at least two "
            "historical recording sessions."
        )
    validation_groups = _choose_holdout(
        samples,
        groups,
        target_count,
    )
    training_labels = {
        label
        for group, label in samples
        if group not in validation_groups
    }
    if len(training_labels) < 2:
        raise ValueError(
            "Historical recording sessions cannot provide class-complete "
            "training and validation partitions."
        )
    return validation_groups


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


class AiOccupancyDetector:
    def __init__(
        self,
        *,
        required_observations: int = 3,
        required_agreement: int = 2,
        model: OccupancyAiModel | None = None,
    ) -> None:
        if required_observations < 1:
            raise ValueError("At least one occupancy observation is required.")
        if not 1 <= required_agreement <= required_observations:
            raise ValueError(
                "Required agreement must fit within the observation window."
            )
        self.model = model if model is not None else OccupancyAiModel()
        self._required_observations = required_observations
        self._required_agreement = required_agreement
        self._history: deque[NDArray[np.bool_]] = deque(
            maxlen=required_observations
        )

    def reset(self) -> None:
        self.reset_observations()

    def reset_observations(self) -> None:
        self._history.clear()

    def observe(
        self,
        frame: ImageArray,
        camera_grid: FloatArray,
        ui_quarter_turns: int = 0,
    ) -> OccupancyUpdate:
        if ui_quarter_turns not in (0, 1, 2, 3):
            raise ValueError("Board orientation must be a quarter-turn count.")
        view = normalize_view(frame, camera_grid)
        probabilities = np.asarray(
            self.model.predict_batch([
                view.square(row, column)
                for row in range(8)
                for column in range(8)
            ]),
            dtype=np.float32,
        ).reshape(8, 8)
        occupied = probabilities >= self.model.threshold
        self._history.append(occupied)
        observation_count = len(self._history)
        if observation_count < self._required_observations:
            return OccupancyUpdate(
                "stabilizing",
                observation_count,
                self._required_observations,
                None,
            )
        history = np.asarray(self._history)
        occupied_count = np.count_nonzero(history, axis=0)
        empty_count = observation_count - occupied_count
        labels = np.full((8, 8), "unknown", dtype="<U8")
        labels[occupied_count >= self._required_agreement] = "occupied"
        labels[empty_count >= self._required_agreement] = "empty"
        return OccupancyUpdate(
            "stable",
            observation_count,
            self._required_observations,
            OccupancyResult(labels, probabilities),
        )


def ai_empty_square_candidates(
    frame: ImageArray,
    camera_grid: FloatArray,
) -> NDArray[np.bool_]:
    detector = AiOccupancyDetector(
        required_observations=1,
        required_agreement=1,
    )
    update = detector.observe(frame, camera_grid)
    if update.result is None:
        raise ValueError("Occupancy AI could not classify the board.")
    return np.asarray(update.result.labels == "empty", dtype=np.bool_)
