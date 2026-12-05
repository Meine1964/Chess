import hashlib
import json

import numpy as np
import pytest

from src.chess_camera.occupancy_ai import (
    AiOccupancyDetector,
    MODEL_CHANNELS,
    MODEL_INPUT_SIZE,
    OccupancyAiModel,
    OccupancyMetrics,
    choose_occupancy_session_splits,
    occupancy_metrics,
    prepare_occupancy_input,
    select_occupancy_threshold,
)


def test_prepare_occupancy_input_adds_exact_validity_channel() -> None:
    image = np.full((40, 60, 3), 127, np.uint8)
    valid = np.full((40, 60), 255, np.uint8)
    valid[:, :30] = 0

    prepared = prepare_occupancy_input(image, valid)

    assert prepared.shape == (
        MODEL_CHANNELS,
        MODEL_INPUT_SIZE,
        MODEL_INPUT_SIZE,
    )
    assert prepared.dtype == np.float32
    assert np.all(prepared[3, :, :MODEL_INPUT_SIZE // 2] == 0)
    assert np.all(prepared[3, :, MODEL_INPUT_SIZE // 2:] == 1)


def test_ai_occupancy_detector_requires_stable_model_agreement() -> None:
    class Model:
        threshold = 0.5
        model_digest = "test-model"

        def __init__(self) -> None:
            self.calls = 0

        def predict_batch(self, samples):
            assert len(samples) == 64
            self.calls += 1
            occupied = {0, 9} if self.calls != 2 else {0, 10}
            return [
                0.9 if index in occupied else 0.1
                for index in range(64)
            ]

    frame = np.full((300, 300, 3), 80, np.uint8)
    grid = np.zeros((9, 9, 2), np.float32)
    grid[:, :, 0] = np.linspace(50, 250, 9)[None, :]
    grid[:, :, 1] = np.linspace(50, 250, 9)[:, None]
    detector = AiOccupancyDetector(model=Model())

    first = detector.observe(frame, grid)
    second = detector.observe(frame, grid)
    stable = detector.observe(frame, grid)

    assert first.state == "stabilizing"
    assert first.result is None
    assert second.state == "stabilizing"
    assert second.result is None
    assert stable.state == "stable"
    assert stable.result is not None
    assert stable.result.occupied_squares == frozenset({(0, 0), (1, 1)})

    detector.reset_observations()
    assert detector.observe(frame, grid).observation_count == 1


def test_occupancy_session_splits_are_disjoint_and_deterministic() -> None:
    samples = [
        (session, label)
        for session in "abcdef"
        for label in ("empty", "occupied")
        for _index in range(2)
    ]

    first = choose_occupancy_session_splits(samples)
    second = choose_occupancy_session_splits(samples)

    assert first == second
    training, validation, test = first
    assert training
    assert validation
    assert test
    assert not training & validation
    assert not training & test
    assert not validation & test
    assert training | validation | test == set("abcdef")


def test_threshold_and_metrics_are_occupancy_specific() -> None:
    labels = [0, 0, 1, 1]
    probabilities = [0.1, 0.4, 0.6, 0.9]

    threshold, metrics = select_occupancy_threshold(
        labels,
        probabilities,
    )

    assert threshold <= 0.6
    assert metrics.balanced_accuracy == 1.0
    assert occupancy_metrics(
        labels,
        probabilities,
        0.5,
    ) == OccupancyMetrics(
        precision=1.0,
        recall=1.0,
        false_occupied_rate=0.0,
        false_empty_rate=0.0,
        balanced_accuracy=1.0,
    )


def test_runtime_model_validates_metadata_and_predicts_batch(
    tmp_path,
    monkeypatch,
) -> None:
    model_path = tmp_path / "occupancy.onnx"
    model_bytes = b"fake onnx"
    model_path.write_bytes(model_bytes)
    model_path.with_suffix(".json").write_text(json.dumps({
        "schema_version": 1,
        "input_size": MODEL_INPUT_SIZE,
        "input_channels": MODEL_CHANNELS,
        "threshold": 0.6,
        "onnx_sha256": hashlib.sha256(model_bytes).hexdigest(),
    }))

    class Network:
        def setInput(self, value) -> None:
            assert value.shape == (2, 4, 128, 128)

        def forward(self):
            return np.array([[0.0], [2.0]], np.float32)

    monkeypatch.setattr(
        "src.chess_camera.occupancy_ai.cv2.dnn.readNetFromONNX",
        lambda value: Network(),
    )
    model = OccupancyAiModel(model_path)
    assert model.model_digest == hashlib.sha256(model_bytes).hexdigest()
    image = np.zeros((32, 32, 3), np.uint8)
    valid = np.full((32, 32), 255, np.uint8)

    probabilities = model.predict_batch([
        (image, valid),
        (image, valid),
    ])

    assert probabilities[0] == pytest.approx(0.5)
    assert probabilities[1] == pytest.approx(0.880797, abs=1e-6)
