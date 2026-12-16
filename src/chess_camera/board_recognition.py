"""Whole-board occupancy and piece-colour recognition."""

from __future__ import annotations

import hashlib
import json
from collections import deque
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from typing import Literal, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from .board_detector import FloatArray, ImageArray
from .model_installation import gameplay_model_path
from .chess_position import Square
from .occupancy import ObservedPieceColour, OccupancyResult, OccupancyUpdate
from .whole_board_data import CANONICAL_IMAGE_SIZE, board_region, canonical_board_image

MODEL_SCHEMA_VERSION = 1
MODEL_INPUT_SIZE = 512
SUPPORTED_MODEL_INPUT_SIZES = (384, MODEL_INPUT_SIZE)
MODEL_CHANNELS = 3
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "models" / "board-recognition.onnx"
)

PieceColorLabel = Literal["empty", "white", "black", "uncertain"]


def _confident_colour(probability: float, threshold: float) -> ObservedPieceColour | None:
    if probability >= threshold:
        return "white"
    if probability <= 1.0 - threshold:
        return "black"
    return None


@dataclass(frozen=True)
class BoardProbabilities:
    occupancy: NDArray[np.float32]
    white: NDArray[np.float32]


@dataclass(frozen=True)
class PieceColorClassification:
    label: PieceColorLabel
    distance: float
    margin: float


class BoardPredictor(Protocol):
    occupancy_threshold: float
    occupancy_uncertainty: float
    colour_confidence_threshold: float
    model_digest: str

    def predict(self, canonical: ImageArray) -> BoardProbabilities: ...


def prepare_board_input(
    canonical: ImageArray,
    *,
    size: int = MODEL_INPUT_SIZE,
) -> NDArray[np.float32]:
    board = board_region(canonical)
    resized = cv2.resize(board, (size, size), interpolation=cv2.INTER_AREA)
    rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32)


def _sigmoid(values: NDArray[np.float32]) -> NDArray[np.float32]:
    return np.asarray(
        1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0))),
        dtype=np.float32,
    )


class BoardRecognitionModel:
    def __init__(
        self, path: Path | None = None, *, measure_inference: bool = False,
    ) -> None:
        if path is None:
            path = gameplay_model_path(DEFAULT_MODEL_PATH)
        metadata_path = path.with_suffix(".json")
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            model_bytes = path.read_bytes()
        except OSError as error:
            raise ValueError(
                f"Board Recognition AI model is unavailable: {error}"
            ) from error
        digest = hashlib.sha256(model_bytes).hexdigest()
        if (
            not isinstance(metadata, dict)
            or metadata.get("schema_version") != MODEL_SCHEMA_VERSION
            or type(metadata.get("input_size")) is not int
            or metadata["input_size"] not in SUPPORTED_MODEL_INPUT_SIZES
            or metadata.get("input_channels") != MODEL_CHANNELS
            or metadata.get("output_order") != ["occupancy", "white"]
            or metadata.get("square_order") != "a8-h8,...,a1-h1"
            or metadata.get("onnx_sha256") != digest
        ):
            raise ValueError("Board Recognition AI metadata is incompatible.")
        occupancy_threshold = metadata.get("occupancy_threshold")
        occupancy_uncertainty = metadata.get("occupancy_uncertainty")
        colour_threshold = metadata.get("colour_confidence_threshold")
        if (
            not isinstance(occupancy_threshold, (int, float))
            or not 0.0 < occupancy_threshold < 1.0
            or not isinstance(occupancy_uncertainty, (int, float))
            or not 0.0 <= occupancy_uncertainty < 0.5
            or not isinstance(colour_threshold, (int, float))
            or not 0.5 <= colour_threshold < 1.0
        ):
            raise ValueError("Board Recognition AI thresholds are invalid.")
        try:
            self._network = cv2.dnn.readNetFromONNX(str(path))
        except cv2.error as error:
            raise ValueError(
                f"Board Recognition AI model could not be loaded: {error}"
            ) from error
        if set(self._network.getUnconnectedOutLayersNames()) != {"occupancy", "white"}:
            raise ValueError("Board Recognition AI must declare occupancy and white outputs.")
        self.occupancy_threshold = float(occupancy_threshold)
        self.occupancy_uncertainty = float(occupancy_uncertainty)
        self.colour_confidence_threshold = float(colour_threshold)
        self.model_digest = digest
        self.input_size: int = metadata["input_size"]
        self._measure_inference = measure_inference
        self.last_inference_ms: float | None = None

    def predict(self, canonical: ImageArray) -> BoardProbabilities:
        tensor = prepare_board_input(canonical, size=self.input_size)[None, ...]
        try:
            self._network.setInput(tensor)
            start = perf_counter_ns() if self._measure_inference else None
            outputs = self._network.forward(("occupancy", "white"))
            if start is not None:
                self.last_inference_ms = (perf_counter_ns() - start) / 1e6
        except cv2.error as error:
            raise ValueError(
                f"Board Recognition AI inference failed: {error}"
            ) from error
        if not isinstance(outputs, (tuple, list)) or len(outputs) != 2:
            raise ValueError("Board Recognition AI returned unexpected outputs.")
        occupancy = np.asarray(outputs[0], np.float32).reshape(-1)
        white = np.asarray(outputs[1], np.float32).reshape(-1)
        if occupancy.size != 64 or white.size != 64:
            raise ValueError("Board Recognition AI must return two 8x8 grids.")
        return BoardProbabilities(
            _sigmoid(occupancy.reshape(8, 8)),
            _sigmoid(white.reshape(8, 8)),
        )


class BoardRecognitionDetector:
    def __init__(
        self,
        *,
        required_observations: int = 3,
        required_agreement: int = 2,
        model: BoardPredictor | None = None,
    ) -> None:
        if required_observations < 1:
            raise ValueError("At least one board observation is required.")
        if not 1 <= required_agreement <= required_observations:
            raise ValueError("Required agreement must fit the observation window.")
        self._model = model
        self._required_observations = required_observations
        self._required_agreement = required_agreement
        self._history: deque[NDArray[np.int8]] = deque(
            maxlen=required_observations
        )
        self.latest: BoardProbabilities | None = None
        self.latest_uncertain_predictions = 0

    @property
    def loaded_model_digest(self) -> str | None:
        return None if self._model is None else self._model.model_digest

    @property
    def model(self) -> BoardPredictor:
        if self._model is None:
            self._model = BoardRecognitionModel()
        return self._model

    def reset(self) -> None:
        self._history.clear()
        self.latest = None
        self.latest_uncertain_predictions = 0

    def set_model(self, model: BoardPredictor) -> None:
        self._model = model
        self.reset()

    def reset_observations(self) -> None:
        self.reset()

    def observe(
        self,
        frame: ImageArray,
        camera_grid: FloatArray,
        white_quarter_turns: int = 0,
    ) -> OccupancyUpdate:
        canonical = canonical_board_image(
            frame,
            camera_grid,
            white_quarter_turns,
        )
        prediction = self.model.predict(canonical)
        self.latest = prediction
        low = self.model.occupancy_threshold - self.model.occupancy_uncertainty
        high = self.model.occupancy_threshold + self.model.occupancy_uncertainty
        classes = np.full((8, 8), -1, dtype=np.int8)
        classes[prediction.occupancy <= low] = 0
        classes[prediction.occupancy >= high] = 1
        self.latest_uncertain_predictions = int(np.count_nonzero(classes == -1))
        self._history.append(classes)
        count = len(self._history)
        if count < self._required_observations:
            return OccupancyUpdate(
                "stabilizing", count, self._required_observations, None
            )
        history = np.asarray(self._history)
        occupied_count = np.count_nonzero(history == 1, axis=0)
        empty_count = np.count_nonzero(history == 0, axis=0)
        labels = np.full((8, 8), "unknown", dtype="<U8")
        labels[occupied_count >= self._required_agreement] = "occupied"
        labels[empty_count >= self._required_agreement] = "empty"
        colours: dict[Square, ObservedPieceColour] = {}
        threshold = self.model.colour_confidence_threshold
        for row, column in np.argwhere((labels == "occupied") & (classes == 1)):
            square = int(row), int(column)
            colour = _confident_colour(float(prediction.white[square]), threshold)
            if colour is not None:
                colours[square] = colour
        return OccupancyUpdate(
            "stable",
            count,
            self._required_observations,
            OccupancyResult(labels, prediction.occupancy, colours),
        )


def load_playable_model(
    path: Path | None, expected_digest: str = "",
) -> BoardRecognitionModel:
    model = BoardRecognitionModel(path)
    if expected_digest and model.model_digest != expected_digest:
        raise ValueError("The selected Board Recognition model has changed on disk.")
    model.predict(
        np.zeros((CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE, 3), dtype=np.uint8)
    )
    return model


def classify_piece_colours(
    model: BoardPredictor,
    frame: ImageArray,
    camera_grid: FloatArray,
    white_quarter_turns: int,
    occupied_squares: Collection[Square] | None,
    *,
    required_colour_squares: Collection[Square] = (),
) -> dict[Square, PieceColorClassification]:
    if occupied_squares is None:
        return {
            (row, column): PieceColorClassification(
                "uncertain", float("inf"), 0.0
            )
            for row in range(8)
            for column in range(8)
        }
    canonical = canonical_board_image(
        frame,
        camera_grid,
        white_quarter_turns,
    )
    probabilities = model.predict(canonical).white
    threshold = model.colour_confidence_threshold
    occupied = frozenset(occupied_squares)
    required = frozenset(required_colour_squares)
    result: dict[Square, PieceColorClassification] = {}
    for row in range(8):
        for column in range(8):
            square = (row, column)
            if square not in occupied and square not in required:
                result[square] = PieceColorClassification("empty", 0.0, 1.0)
                continue
            probability = float(probabilities[row, column])
            colour = _confident_colour(probability, threshold)
            if colour == "white":
                label: PieceColorLabel = "white"
                distance = 1.0 - probability
                margin = probability - threshold
            elif colour == "black":
                label = "black"
                distance = probability
                margin = 1.0 - threshold - probability
            else:
                label = "uncertain"
                distance = abs(probability - 0.5)
                margin = 0.0
            result[square] = PieceColorClassification(label, distance, margin)
    return result


def ai_empty_square_candidates(
    frame: ImageArray,
    camera_grid: FloatArray,
) -> NDArray[np.bool_]:
    detector = BoardRecognitionDetector(
        required_observations=1,
        required_agreement=1,
    )
    update = detector.observe(frame, camera_grid)
    if update.result is None:
        raise ValueError("Board Recognition AI could not classify the board.")
    return np.asarray(update.result.labels == "empty", dtype=np.bool_)
