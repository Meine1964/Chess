import hashlib
import json

import numpy as np
import pytest

from src.chess_camera.piece_colour_ai import (
    PieceColourAiModel,
    PieceColourMetrics,
    choose_piece_colour_session_splits,
    piece_colour_metrics,
    select_piece_colour_threshold,
)


def test_piece_colour_metrics_include_uncertain_as_missed() -> None:
    metrics = piece_colour_metrics(
        [0, 0, 1, 1],
        [0.1, 0.45, 0.55, 0.9],
        0.8,
    )

    assert metrics == PieceColourMetrics(
        white_recall=0.5,
        black_recall=0.5,
        balanced_accuracy=0.5,
        classified_accuracy=1.0,
        coverage=0.5,
    )
    threshold, selected = select_piece_colour_threshold(
        [0, 0, 1, 1],
        [0.0, 0.2, 0.8, 1.0],
    )
    assert threshold <= 0.8
    assert selected.balanced_accuracy == 1.0


def test_piece_colour_splits_are_session_grouped() -> None:
    samples = [
        (session, colour)
        for session in "abcdef"
        for colour in ("white", "black")
        for _index in range(2)
    ]

    training, validation, test = choose_piece_colour_session_splits(samples)

    assert training and validation and test
    assert not training & validation
    assert not training & test
    assert not validation & test


def test_piece_colour_runtime_validates_and_classifies(
    tmp_path,
    monkeypatch,
) -> None:
    model_path = tmp_path / "piece-colour.onnx"
    model_bytes = b"fake onnx"
    model_path.write_bytes(model_bytes)
    model_path.with_suffix(".json").write_text(json.dumps({
        "schema_version": 1,
        "input_size": 128,
        "input_channels": 4,
        "confidence_threshold": 0.8,
        "onnx_sha256": hashlib.sha256(model_bytes).hexdigest(),
    }))

    class Network:
        def setInput(self, value) -> None:
            assert value.shape == (3, 4, 128, 128)

        def forward(self):
            return np.array([[-3.0], [0.0], [3.0]], np.float32)

    monkeypatch.setattr(
        "src.chess_camera.piece_colour_ai.cv2.dnn.readNetFromONNX",
        lambda value: Network(),
    )
    model = PieceColourAiModel(model_path)
    image = np.zeros((32, 32, 3), np.uint8)
    valid = np.full((32, 32), 255, np.uint8)

    probabilities = model.predict_batch([
        (image, valid),
        (image, valid),
        (image, valid),
    ])

    assert model.classify(probabilities[0]) == "black"
    assert model.classify(probabilities[1]) == "uncertain"
    assert model.classify(probabilities[2]) == "white"
    with pytest.raises(ValueError, match="between 0 and 1"):
        model.classify(1.1)
