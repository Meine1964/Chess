import hashlib
import json
from time import monotonic

import numpy as np
import pytest

from src.chess_camera.hand_ai import (
    MODEL_CHANNELS,
    MODEL_INPUT_SIZE,
    BinaryMetrics,
    HAND_AI_DIAGNOSTIC_THRESHOLD,
    HandAiModel,
    binary_metrics,
    choose_validation_groups,
    prepare_hand_input,
    select_threshold,
)


def test_prepare_hand_input_adds_exact_validity_channel() -> None:
    image = np.full((32, 48, 3), 127, np.uint8)
    valid = np.full((32, 48), 255, np.uint8)
    valid[:, :24] = 0
    prepared = prepare_hand_input(image, valid)
    assert prepared.shape == (MODEL_CHANNELS, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)
    assert prepared.dtype == np.float32
    assert np.all(prepared[3, :, :MODEL_INPUT_SIZE // 2] == 0)
    assert np.all(prepared[3, :, MODEL_INPUT_SIZE // 2:] == 1)


def test_group_split_is_balanced_and_deterministic() -> None:
    samples = [
        ("a", "clear"), ("a", "crossing"),
        ("b", "clear"), ("b", "clear"),
        ("c", "crossing"), ("c", "crossing"),
        ("d", "clear"), ("d", "crossing"),
        ("e", "clear"), ("e", "crossing"),
    ]
    selected = choose_validation_groups(samples)
    assert selected == choose_validation_groups(samples)
    labels = [label for group, label in samples if group in selected]
    assert set(labels) == {"clear", "crossing"}
    assert selected != frozenset({"a", "b", "c", "d", "e"})


def test_hand_group_split_remains_bounded_for_many_groups() -> None:
    samples = [
        (f"session-{session:02d}", label)
        for session in range(40)
        for label in ("clear", "crossing")
        for _index in range(4)
    ]

    started = monotonic()
    selected = choose_validation_groups(samples)

    assert monotonic() - started < 2.0
    labels = [
        label for session, label in samples
        if session in selected
    ]
    assert set(labels) == {"clear", "crossing"}


def test_threshold_prioritizes_recall_and_reports_safety_errors() -> None:
    labels = [0, 0, 1, 1]
    probabilities = [0.1, 0.4, 0.6, 0.9]
    threshold, metrics = select_threshold(
        labels, probabilities, minimum_recall=1.0,
    )
    assert threshold <= 0.6
    assert metrics.recall == 1.0
    assert binary_metrics(labels, probabilities, 0.5) == BinaryMetrics(
        precision=1.0,
        recall=1.0,
        false_clear_rate=0.0,
        false_block_rate=0.0,
        balanced_accuracy=1.0,
    )


def test_edge_case_can_use_diagnostic_threshold(tmp_path, monkeypatch) -> None:
    model_path = tmp_path / "hand.onnx"
    model_bytes = b"fake onnx"
    model_path.write_bytes(model_bytes)
    model_path.with_suffix(".json").write_text(json.dumps({
        "schema_version": 1,
        "input_size": MODEL_INPUT_SIZE,
        "input_channels": MODEL_CHANNELS,
        "threshold": 0.0032,
        "edge_case_logit_margin": 1.5,
        "onnx_sha256": hashlib.sha256(model_bytes).hexdigest(),
    }))
    monkeypatch.setattr("cv2.dnn.readNetFromONNX", lambda _path: object())
    model = HandAiModel(model_path)

    assert model.is_edge_case(
        HAND_AI_DIAGNOSTIC_THRESHOLD,
        threshold=HAND_AI_DIAGNOSTIC_THRESHOLD,
    )
    assert not model.is_edge_case(
        0.0032,
        threshold=HAND_AI_DIAGNOSTIC_THRESHOLD,
    )


def test_runtime_model_validates_metadata_and_predicts(tmp_path, monkeypatch) -> None:
    model_path = tmp_path / "hand.onnx"
    model_bytes = b"fake onnx"
    model_path.write_bytes(model_bytes)
    model_path.with_suffix(".json").write_text(json.dumps({
        "schema_version": 1,
        "input_size": MODEL_INPUT_SIZE,
        "input_channels": MODEL_CHANNELS,
        "threshold": 0.6,
        "edge_case_logit_margin": 1.5,
        "onnx_sha256": hashlib.sha256(model_bytes).hexdigest(),
    }))

    class Network:
        def setInput(self, value) -> None:
            assert value.shape == (1, 4, 128, 128)

        def forward(self):
            return np.array([[0.0]], np.float32)

    monkeypatch.setattr(
        "src.chess_camera.hand_ai.cv2.dnn.readNetFromONNX",
        lambda value: Network(),
    )
    model = HandAiModel(model_path)
    probability = model.predict(
        np.zeros((32, 32, 3), np.uint8),
        np.full((32, 32), 255, np.uint8),
    )
    assert probability == pytest.approx(0.5)
    assert not model.is_edge_case(0.01)
    assert model.is_edge_case(0.6)
