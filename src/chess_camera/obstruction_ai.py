"""Current-image full-view obstruction recognition."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from .board_detector import FloatArray, ImageArray
from .model_installation import gameplay_model_path
from .whole_board_data import canonical_board_image

MODEL_SCHEMA_VERSION = 1
MODEL_INPUT_SIZE = 256
MODEL_CHANNELS = 3
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "models" / "obstruction-detection.onnx"
)
ObstructionDecision = Literal["clear", "obstructed", "unknown"]
OBSTRUCTION_MAX_OBSERVATION_GAP_MS = 500
OBSTRUCTION_REQUIRED_CLEAR_FRAMES = 4


@dataclass(frozen=True)
class ObstructionGateStatus:
    blocking: bool
    clear_count: int
    clear_duration_ms: float
    observation_gap_ms: float | None
    reset_reason: str | None


class ObstructionClearGate:
    def __init__(
        self,
        *,
        required_clear_frames: int = OBSTRUCTION_REQUIRED_CLEAR_FRAMES,
        minimum_clear_ms: float = 100.0,
        maximum_gap_ms: float = OBSTRUCTION_MAX_OBSERVATION_GAP_MS,
    ) -> None:
        if required_clear_frames < 1:
            raise ValueError("Required clear frames must be positive.")
        if minimum_clear_ms < 0:
            raise ValueError("Minimum clear duration cannot be negative.")
        if maximum_gap_ms <= 0:
            raise ValueError("Maximum observation gap must be positive.")
        self._required_clear_frames = required_clear_frames
        self._minimum_clear_ms = minimum_clear_ms
        self._maximum_gap_ms = maximum_gap_ms
        self.reset()

    def reset(self) -> None:
        self._clear_count = 0
        self._first_clear_at: float | None = None
        self._last_observed_at: float | None = None
        self.latest: ObstructionGateStatus | None = None

    def observe(
        self,
        decision: ObstructionDecision,
        *,
        observed_at: float | None = None,
    ) -> bool:
        at = monotonic() if observed_at is None else observed_at
        gap_ms = (
            None
            if self._last_observed_at is None
            else max(0.0, (at - self._last_observed_at) * 1000)
        )
        reset_reason: str | None = None
        if (
            gap_ms is not None
            and gap_ms > self._maximum_gap_ms
        ):
            self._clear_count = 0
            self._first_clear_at = None
            reset_reason = "observation-gap"
        self._last_observed_at = at
        if decision == "clear":
            if self._first_clear_at is None:
                self._first_clear_at = at
            self._clear_count = min(
                self._clear_count + 1,
                self._required_clear_frames,
            )
        else:
            self._clear_count = 0
            self._first_clear_at = None
            reset_reason = decision
        clear_ms = (
            0.0
            if self._first_clear_at is None
            else max(0.0, (at - self._first_clear_at) * 1000)
        )
        blocking = decision != "clear" or (
            self._clear_count < self._required_clear_frames
            or clear_ms < self._minimum_clear_ms
        )
        self.latest = ObstructionGateStatus(
            blocking,
            self._clear_count,
            clear_ms,
            gap_ms,
            reset_reason,
        )
        return blocking


def load_evaluated_obstruction_model(path: Path, expected_digest: str) -> "ObstructionAiModel":
    model = ObstructionAiModel(path)
    if model.model_digest != expected_digest:
        raise ValueError("The obstruction model no longer matches the evaluated result.")
    return model


@dataclass(frozen=True)
class ObstructionResult:
    decision: ObstructionDecision
    probability: float


def prepare_obstruction_input(
    canonical: ImageArray,
    *,
    size: int = MODEL_INPUT_SIZE,
) -> NDArray[np.float32]:
    if (
        canonical.dtype != np.uint8
        or canonical.ndim != 3
        or canonical.shape[2] != 3
        or canonical.shape[0] != canonical.shape[1]
    ):
        raise ValueError("Obstruction AI requires a square uint8 BGR image.")
    resized = cv2.resize(canonical, (size, size), interpolation=cv2.INTER_AREA)
    rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32)


class ObstructionAiModel:
    def __init__(self, path: Path = DEFAULT_MODEL_PATH) -> None:
        metadata_path = path.with_suffix(".json")
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            model_bytes = path.read_bytes()
        except OSError as error:
            raise ValueError(f"Obstruction AI model is unavailable: {error}") from error
        digest = hashlib.sha256(model_bytes).hexdigest()
        if not isinstance(metadata, dict):
            raise ValueError("Obstruction AI metadata is invalid.")
        threshold = metadata.get("threshold")
        uncertainty = metadata.get("uncertainty")
        if (
            metadata.get("schema_version") != MODEL_SCHEMA_VERSION
            or metadata.get("input_size") != MODEL_INPUT_SIZE
            or metadata.get("input_channels") != MODEL_CHANNELS
            or metadata.get("onnx_sha256") != digest
            or not isinstance(threshold, (int, float))
            or not 0.0 < threshold < 1.0
            or not isinstance(uncertainty, (int, float))
            or not 0.0 <= uncertainty < 0.5
        ):
            raise ValueError("Obstruction AI metadata is invalid.")
        try:
            self._network = cv2.dnn.readNetFromONNX(str(path))
        except cv2.error as error:
            raise ValueError(
                f"Obstruction AI model could not be loaded: {error}"
            ) from error
        self.threshold = float(threshold)
        self.uncertainty = float(uncertainty)
        self.model_digest = digest

    def predict(self, canonical: ImageArray) -> float:
        self._network.setInput(prepare_obstruction_input(canonical)[None, ...])
        try:
            output = self._network.forward()
        except cv2.error as error:
            raise ValueError(f"Obstruction AI inference failed: {error}") from error
        values = np.asarray(output, np.float32).reshape(-1)
        if values.size != 1:
            raise ValueError("Obstruction AI returned an unexpected output.")
        return float(1.0 / (1.0 + np.exp(-np.clip(values[0], -30.0, 30.0))))

    def classify(self, probability: float) -> ObstructionDecision:
        if not 0.0 <= probability <= 1.0:
            raise ValueError("Obstruction probability must be between 0 and 1.")
        if probability >= self.threshold + self.uncertainty:
            return "obstructed"
        if probability <= self.threshold - self.uncertainty:
            return "clear"
        return "unknown"


class ObstructionDetector:
    def __init__(self, model: ObstructionAiModel | None = None) -> None:
        self._model = model
        self.latest = ObstructionResult("unknown", 1.0)

    @property
    def model(self) -> ObstructionAiModel:
        if self._model is None:
            self._model = ObstructionAiModel(gameplay_model_path(DEFAULT_MODEL_PATH))
        return self._model

    def observe(
        self,
        frame: ImageArray,
        camera_grid: FloatArray,
        white_quarter_turns: int,
    ) -> ObstructionResult:
        canonical = canonical_board_image(
            frame,
            camera_grid,
            white_quarter_turns,
        )
        probability = self.model.predict(canonical)
        self.latest = ObstructionResult(
            self.model.classify(probability),
            probability,
        )
        return self.latest
