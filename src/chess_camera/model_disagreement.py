"""Non-authoritative model predictions for targeted label review."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Protocol, Sequence

from .board_detector import ImageArray
from .hand_ai import DEFAULT_MODEL_PATH as HAND_MODEL_PATH
from .hand_ai import HandAiModel
from .occupancy_ai import DEFAULT_MODEL_PATH as OCCUPANCY_MODEL_PATH
from .occupancy_ai import OccupancyAiModel
from .piece_colour_ai import DEFAULT_MODEL_PATH as PIECE_COLOUR_MODEL_PATH
from .piece_colour_ai import PieceColourAiModel
from .vision_data import Mask, StoredSample, VisionDataset

ReviewKind = Literal["occupancy", "hand"]
StopRequested = Callable[[], bool]
ProgressCallback = Callable[[int, int], None]
_OCCUPANCY_DISAGREEMENT_CONFIDENCE = 0.80
_BATCH_SIZE = 32


class BatchPredictor(Protocol):
    model_digest: str

    def predict_batch(
        self,
        samples: Sequence[tuple[ImageArray, Mask]],
    ) -> list[float]: ...


class OccupancyPredictor(BatchPredictor, Protocol):
    threshold: float


class PieceColourPredictor(BatchPredictor, Protocol):
    confidence_threshold: float

    def classify(self, probability: float) -> str: ...


class HandPredictor(BatchPredictor, Protocol):
    threshold: float

    def is_edge_case(self, probability: float) -> bool: ...


@dataclass(frozen=True)
class ModelDayContext:
    model_digest: str
    training_days: frozenset[str]
    validation_days: frozenset[str]
    test_days: frozenset[str]
    has_day_metadata: bool
    training_sample_ids: frozenset[str] = frozenset()
    validation_sample_ids: frozenset[str] = frozenset()
    has_sample_metadata: bool = False

    def role(self, day: str, sample_id: str | None = None) -> str:
        if self.has_sample_metadata and sample_id is not None:
            if sample_id in self.training_sample_ids:
                return "training sample"
            if sample_id in self.validation_sample_ids:
                return "validation sample"
            return "unseen sample"
        if day in self.training_days:
            return "training day"
        if day in self.validation_days:
            return "validation day"
        if day in self.test_days:
            return "test day"
        return "unseen day" if self.has_day_metadata else "legacy-unknown day"


@dataclass(frozen=True)
class ModelPrediction:
    occupancy_probability: float | None = None
    occupancy_threshold: float | None = None
    occupancy_day_role: str | None = None
    piece_colour_probability: float | None = None
    piece_colour_label: str | None = None
    piece_colour_threshold: float | None = None
    piece_colour_day_role: str | None = None
    hand_probability: float | None = None
    hand_threshold: float | None = None
    hand_edge_case: bool = False
    hand_day_role: str | None = None

    def disagreement_reasons(self, record: StoredSample) -> tuple[str, ...]:
        reasons: list[str] = []
        if (
            record.kind == "occupancy"
            and record.reviewed
            and not record.demo
            and record.label in ("empty", "occupied")
            and self.occupancy_probability is not None
            and self.occupancy_threshold is not None
        ):
            probability = self.occupancy_probability
            predicted_occupied = probability >= self.occupancy_threshold
            confident_opposite = (
                record.label == "empty"
                and predicted_occupied
                and probability >= _OCCUPANCY_DISAGREEMENT_CONFIDENCE
                or record.label == "occupied"
                and not predicted_occupied
                and probability <= 1.0 - _OCCUPANCY_DISAGREEMENT_CONFIDENCE
            )
            if confident_opposite:
                predicted = "occupied" if predicted_occupied else "empty"
                confidence = (
                    probability if predicted_occupied else 1.0 - probability
                )
                reasons.append(
                    "Occupancy label "
                    f"{record.label}; model predicts {predicted} at "
                    f"{confidence:.1%} confidence "
                    f"({probability:.1%} occupied, threshold "
                    f"{self.occupancy_threshold:.1%}, "
                    f"{self.occupancy_day_role})."
                )
        colour = record.metadata.get("piece_colour")
        if (
            record.kind == "occupancy"
            and record.reviewed
            and not record.demo
            and record.label == "occupied"
            and colour in ("white", "black")
            and self.piece_colour_probability is not None
            and self.piece_colour_label in ("white", "black")
            and self.piece_colour_label != colour
            and self.piece_colour_threshold is not None
        ):
            probability = self.piece_colour_probability
            confidence = max(probability, 1.0 - probability)
            reasons.append(
                f"Piece colour label {str(colour).title()}; model predicts "
                f"{self.piece_colour_label.title()} at {confidence:.1%} "
                f"confidence ({probability:.1%} White, confidence threshold "
                f"{self.piece_colour_threshold:.1%}, "
                f"{self.piece_colour_day_role})."
            )
        if (
            record.kind == "hand"
            and record.reviewed
            and not record.demo
            and record.label in ("clear", "crossing")
            and self.hand_probability is not None
            and self.hand_threshold is not None
            and not self.hand_edge_case
        ):
            predicted = (
                "crossing"
                if self.hand_probability >= self.hand_threshold
                else "clear"
            )
            if predicted != record.label:
                confidence = (
                    self.hand_probability
                    if predicted == "crossing"
                    else 1.0 - self.hand_probability
                )
                reasons.append(
                    f"Hand label {record.label}; model predicts {predicted} "
                    f"at {confidence:.1%} confidence "
                    f"({self.hand_probability:.1%} crossing, threshold "
                    f"{self.hand_threshold:.1%}, {self.hand_day_role})."
                )
        return tuple(reasons)


def _day_values(metadata: dict[str, object], key: str) -> frozenset[str]:
    value = metadata.get(key, [])
    if not isinstance(value, list) or not all(
        isinstance(day, str) for day in value
    ):
        raise ValueError(f"Model metadata field {key} is invalid.")
    return frozenset(value)


def load_model_day_context(path: Path) -> ModelDayContext:
    try:
        metadata = json.loads(
            path.with_suffix(".json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read model metadata: {error}") from error
    if not isinstance(metadata, dict):
        raise ValueError("Model metadata must be an object.")
    digest = metadata.get("onnx_sha256")
    if not isinstance(digest, str) or not digest:
        raise ValueError("Model metadata has no valid ONNX digest.")
    day_keys = ("training_days", "validation_days", "test_days")
    has_day_metadata = any(key in metadata for key in day_keys)
    sample_keys = ("training_sample_ids", "validation_sample_ids")
    has_sample_metadata = all(key in metadata for key in sample_keys)
    return ModelDayContext(
        digest,
        _day_values(metadata, "training_days"),
        _day_values(metadata, "validation_days"),
        _day_values(metadata, "test_days"),
        has_day_metadata,
        _day_values(metadata, "training_sample_ids"),
        _day_values(metadata, "validation_sample_ids"),
        has_sample_metadata,
    )


def disagreement_model_signature(kind: ReviewKind) -> tuple[str, ...]:
    paths = (
        (OCCUPANCY_MODEL_PATH, PIECE_COLOUR_MODEL_PATH)
        if kind == "occupancy"
        else (HAND_MODEL_PATH,)
    )
    return tuple(load_model_day_context(path).model_digest for path in paths)


def _batches(
    records: list[StoredSample],
    size: int = _BATCH_SIZE,
) -> list[list[StoredSample]]:
    return [
        records[index : index + size]
        for index in range(0, len(records), size)
    ]


def _inputs(
    dataset: VisionDataset,
    records: list[StoredSample],
) -> list[tuple[ImageArray, Mask]]:
    result: list[tuple[ImageArray, Mask]] = []
    for record in records:
        roles = (
            ("crop", "valid")
            if record.kind == "occupancy"
            else ("current", "current_valid")
        )
        images = dataset.images(record.sample_id, roles=roles)
        result.append((images[roles[0]], images[roles[1]]))
    return result


def scan_model_predictions(
    dataset: VisionDataset,
    kind: ReviewKind,
    *,
    occupancy_model: OccupancyPredictor | None = None,
    piece_colour_model: PieceColourPredictor | None = None,
    hand_model: HandPredictor | None = None,
    occupancy_context: ModelDayContext | None = None,
    piece_colour_context: ModelDayContext | None = None,
    hand_context: ModelDayContext | None = None,
    stop_requested: StopRequested = lambda: False,
    progress: ProgressCallback | None = None,
) -> dict[str, ModelPrediction]:
    records = [
        record
        for record in dataset.records()
        if record.kind == kind and record.reviewed and not record.demo
    ]
    predictions: dict[str, ModelPrediction] = {}
    if kind == "hand":
        model = hand_model if hand_model is not None else HandAiModel()
        context = (
            hand_context
            if hand_context is not None
            else load_model_day_context(HAND_MODEL_PATH)
        )
        eligible = [
            record for record in records
            if record.label in ("clear", "crossing")
        ]
        completed = 0
        for batch in _batches(eligible):
            if stop_requested():
                return {}
            probabilities = model.predict_batch(_inputs(dataset, batch))
            for record, probability in zip(batch, probabilities):
                predictions[record.sample_id] = ModelPrediction(
                    hand_probability=probability,
                    hand_threshold=model.threshold,
                    hand_edge_case=model.is_edge_case(probability),
                    hand_day_role=context.role(
                        record.local_capture_day,
                        record.sample_id,
                    ),
                )
            completed += len(batch)
            if progress is not None:
                progress(completed, len(eligible))
        return predictions

    occupancy = (
        occupancy_model if occupancy_model is not None else OccupancyAiModel()
    )
    colour_model = (
        piece_colour_model
        if piece_colour_model is not None
        else PieceColourAiModel()
    )
    occupancy_day_context = (
        occupancy_context
        if occupancy_context is not None
        else load_model_day_context(OCCUPANCY_MODEL_PATH)
    )
    colour_day_context = (
        piece_colour_context
        if piece_colour_context is not None
        else load_model_day_context(PIECE_COLOUR_MODEL_PATH)
    )
    eligible = [
        record for record in records
        if record.label in ("empty", "occupied")
    ]
    colour_records = [
        record for record in eligible
        if record.label == "occupied"
        and record.metadata.get("piece_colour") in ("white", "black")
    ]
    total = len(eligible) + len(colour_records)
    completed = 0
    for batch in _batches(eligible):
        if stop_requested():
            return {}
        probabilities = occupancy.predict_batch(_inputs(dataset, batch))
        for record, probability in zip(batch, probabilities):
            predictions[record.sample_id] = ModelPrediction(
                occupancy_probability=probability,
                occupancy_threshold=occupancy.threshold,
                occupancy_day_role=occupancy_day_context.role(
                    record.local_capture_day,
                    record.sample_id,
                ),
            )
        completed += len(batch)
        if progress is not None:
            progress(completed, total)
    for batch in _batches(colour_records):
        if stop_requested():
            return {}
        probabilities = colour_model.predict_batch(_inputs(dataset, batch))
        for record, probability in zip(batch, probabilities):
            previous = predictions[record.sample_id]
            predictions[record.sample_id] = ModelPrediction(
                occupancy_probability=previous.occupancy_probability,
                occupancy_threshold=previous.occupancy_threshold,
                occupancy_day_role=previous.occupancy_day_role,
                piece_colour_probability=probability,
                piece_colour_label=colour_model.classify(probability),
                piece_colour_threshold=colour_model.confidence_threshold,
                piece_colour_day_role=colour_day_context.role(
                    record.local_capture_day,
                    record.sample_id,
                ),
            )
        completed += len(batch)
        if progress is not None:
            progress(completed, total)
    return predictions
