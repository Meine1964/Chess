"""Runtime contract for the non-authoritative hand-detection model."""

import hashlib
import json
from dataclasses import dataclass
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
HAND_AI_DIAGNOSTIC_THRESHOLD = 0.30
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "models" / "hand-detection.onnx"
)


@dataclass(frozen=True)
class BinaryMetrics:
    precision: float
    recall: float
    false_clear_rate: float
    false_block_rate: float
    balanced_accuracy: float


def prepare_hand_input(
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
        raise ValueError("Hand model input requires a matching uint8 BGR image and mask.")
    resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    resized_valid = cv2.resize(
        valid, (size, size), interpolation=cv2.INTER_NEAREST,
    )
    colour = resized.astype(np.float32) / 255.0
    mask = resized_valid.astype(np.float32) / 255.0
    return np.ascontiguousarray(
        np.concatenate((colour, mask[:, :, None]), axis=2)
        .transpose(2, 0, 1),
        dtype=np.float32,
    )


def binary_metrics(
    labels: list[int],
    probabilities: list[float],
    threshold: float,
) -> BinaryMetrics:
    if len(labels) != len(probabilities) or not labels:
        raise ValueError("Metrics require matching non-empty labels and probabilities.")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("Binary labels must be zero or one.")
    predicted = [probability >= threshold for probability in probabilities]
    true_positive = sum(label == 1 and prediction for label, prediction in zip(labels, predicted))
    false_positive = sum(label == 0 and prediction for label, prediction in zip(labels, predicted))
    true_negative = sum(label == 0 and not prediction for label, prediction in zip(labels, predicted))
    false_negative = sum(label == 1 and not prediction for label, prediction in zip(labels, predicted))
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    specificity = true_negative / max(1, true_negative + false_positive)
    return BinaryMetrics(
        precision=precision,
        recall=recall,
        false_clear_rate=false_negative / max(1, true_positive + false_negative),
        false_block_rate=false_positive / max(1, true_negative + false_positive),
        balanced_accuracy=(recall + specificity) / 2.0,
    )


def select_threshold(
    labels: list[int],
    probabilities: list[float],
    *,
    minimum_recall: float = 0.90,
) -> tuple[float, BinaryMetrics]:
    candidates = sorted({
        0.05,
        0.95,
        *(round(probability, 4) for probability in probabilities),
    })
    measured = [
        (threshold, binary_metrics(labels, probabilities, threshold))
        for threshold in candidates
    ]
    eligible = [
        item for item in measured if item[1].recall >= minimum_recall
    ]
    pool = eligible or measured
    return max(
        pool,
        key=lambda item: (
            item[1].balanced_accuracy,
            item[1].precision,
            item[0],
        ),
    )


def choose_validation_groups(
    samples: list[tuple[str, str]],
    *,
    target_fraction: float = 0.20,
) -> frozenset[str]:
    groups = sorted({group for group, _ in samples})
    if len(groups) < 2:
        raise ValueError(
            "Capture-day-grouped validation requires at least two days."
        )
    total = len(samples)
    total_crossing = sum(label == "crossing" for _, label in samples)
    target_count = total * target_fraction
    target_ratio = total_crossing / total
    summaries = {
        group: (
            sum(row_group == group for row_group, _label in samples),
            sum(
                row_group == group and label == "crossing"
                for row_group, label in samples
            ),
        )
        for group in groups
    }
    beam: dict[tuple[int, int], tuple[str, ...]] = {(0, 0): ()}
    for group, (group_total, group_crossing) in summaries.items():
        expanded = dict(beam)
        for (count, crossing), selected in beam.items():
            key = (
                count + group_total,
                crossing + group_crossing,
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
                + abs(crossing / count - target_ratio)
            ),
            selected,
        )
        for (count, crossing), selected in beam.items()
        if crossing > 0 and count - crossing > 0
    ]
    if not candidates:
        raise ValueError("Could not create a class-complete validation split.")
    return frozenset(min(candidates)[1])


class HandAiModel:
    def __init__(self, path: Path = DEFAULT_MODEL_PATH) -> None:
        metadata_path = path.with_suffix(".json")
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            model_bytes = path.read_bytes()
        except OSError as error:
            raise ValueError(f"Hand AI model is unavailable: {error}") from error
        if (
            not isinstance(metadata, dict)
            or metadata.get("schema_version") != MODEL_SCHEMA_VERSION
            or metadata.get("input_size") != MODEL_INPUT_SIZE
            or metadata.get("input_channels") != MODEL_CHANNELS
        ):
            raise ValueError("Hand AI model metadata is incompatible.")
        threshold = metadata.get("threshold")
        margin = metadata.get("edge_case_logit_margin")
        digest = metadata.get("onnx_sha256")
        if (
            not isinstance(threshold, (int, float))
            or not 0.0 < threshold < 1.0
            or not isinstance(margin, (int, float))
            or not 0.0 < margin < 10.0
            or digest != hashlib.sha256(model_bytes).hexdigest()
        ):
            raise ValueError("Hand AI model metadata is invalid.")
        try:
            self._network = cv2.dnn.readNetFromONNX(str(path))
        except cv2.error as error:
            raise ValueError(f"Hand AI model could not be loaded: {error}") from error
        self.threshold = float(threshold)
        self.edge_case_logit_margin = float(margin)
        self.model_digest = str(digest)

    def predict(self, image: ImageArray, valid: Mask) -> float:
        return self.predict_batch([(image, valid)])[0]

    def predict_batch(
        self,
        samples: Sequence[tuple[ImageArray, Mask]],
    ) -> list[float]:
        if not samples:
            return []
        tensor = np.stack([
            prepare_hand_input(image, valid)
            for image, valid in samples
        ])
        self._network.setInput(tensor)
        try:
            output = self._network.forward()
        except cv2.error as error:
            raise ValueError(f"Hand AI inference failed: {error}") from error
        logits = np.asarray(output, dtype=np.float32).reshape(-1)
        if len(logits) != len(samples):
            raise ValueError("Hand AI returned an unexpected batch size.")
        return (
            1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        ).astype(float).tolist()

    def is_edge_case(
        self,
        probability: float,
        *,
        threshold: float | None = None,
    ) -> bool:
        clipped_probability = np.clip(probability, 1e-6, 1.0 - 1e-6)
        clipped_threshold = np.clip(
            self.threshold if threshold is None else threshold,
            1e-6,
            1.0 - 1e-6,
        )
        probability_logit = np.log(
            clipped_probability / (1.0 - clipped_probability)
        )
        threshold_logit = np.log(
            clipped_threshold / (1.0 - clipped_threshold)
        )
        return bool(
            abs(probability_logit - threshold_logit)
            <= self.edge_case_logit_margin
        )
