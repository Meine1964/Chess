from dataclasses import replace

import numpy as np

from src.chess_camera.model_disagreement import (
    ModelDayContext,
    scan_model_predictions,
)
from src.chess_camera.vision_data import VisionDataset, VisionSample


class FakeOccupancyModel:
    threshold = 0.5
    model_digest = "occupancy"

    def __init__(self, probabilities):
        self.probabilities = probabilities

    def predict_batch(self, samples):
        assert len(samples) == len(self.probabilities)
        return list(self.probabilities)


class FakePieceColourModel:
    confidence_threshold = 0.8
    model_digest = "colour"

    def predict_batch(self, samples):
        assert len(samples) == 2
        return [0.05, 0.05]

    def classify(self, probability):
        if probability >= self.confidence_threshold:
            return "white"
        if probability <= 1.0 - self.confidence_threshold:
            return "black"
        return "uncertain"


class FakeHandModel:
    threshold = 0.5
    model_digest = "hand"

    def predict_batch(self, samples):
        assert len(samples) == 2
        return [0.95, 0.49]

    def is_edge_case(self, probability):
        return 0.4 <= probability <= 0.6


def context(day, *, training=False, validation=False):
    return ModelDayContext(
        "digest",
        frozenset({day}) if training else frozenset(),
        frozenset({day}) if validation else frozenset(),
        frozenset(),
        True,
    )


def test_sample_partitions_override_overlapping_day_roles():
    context = ModelDayContext(
        "digest",
        frozenset({"2026-12-05", "2026-12-06"}),
        frozenset({"2026-12-05"}),
        frozenset(),
        True,
        frozenset({"training"}),
        frozenset({"validation"}),
        True,
    )

    assert context.role("2026-12-05", "training") == "training sample"
    assert context.role("2026-12-05", "validation") == "validation sample"
    assert context.role("2026-12-06", "new") == "unseen sample"


def occupancy_sample(label, colour):
    image = np.full((32, 32, 3), 100, np.uint8)
    valid = np.full((32, 32), 255, np.uint8)
    return VisionSample(
        "occupancy",
        label,
        {"crop": image, "valid": valid},
        {"piece_colour": colour},
        "session",
    )


def hand_sample(label):
    image = np.full((64, 64, 3), 100, np.uint8)
    valid = np.full((64, 64), 255, np.uint8)
    return VisionSample(
        "hand",
        label,
        {"current": image, "current_valid": valid},
        {},
        "session",
    )


def test_occupancy_and_piece_colour_disagreements_are_confident_and_explained(
    tmp_path,
):
    dataset = VisionDataset.create(tmp_path)
    identifiers = dataset.save(
        [
            occupancy_sample("empty", "none"),
            occupancy_sample("occupied", "black"),
            occupancy_sample("occupied", "white"),
        ],
        20_000_000,
        reviewed=True,
    )
    day = dataset.records()[0].local_capture_day

    predictions = scan_model_predictions(
        dataset,
        "occupancy",
        occupancy_model=FakeOccupancyModel([0.95, 0.05, 0.9]),
        piece_colour_model=FakePieceColourModel(),
        occupancy_context=context(day, training=True),
        piece_colour_context=context(day, validation=True),
    )
    records = {record.sample_id: record for record in dataset.records()}

    first = predictions[identifiers[0]].disagreement_reasons(
        records[identifiers[0]]
    )
    second = predictions[identifiers[1]].disagreement_reasons(
        records[identifiers[1]]
    )
    third = predictions[identifiers[2]].disagreement_reasons(
        records[identifiers[2]]
    )

    assert "model predicts occupied" in first[0]
    assert "training day" in first[0]
    assert "model predicts empty" in second[0]
    assert len(third) == 1
    assert "model predicts Black" in third[0]
    assert "validation day" in third[0]
    assert not predictions[identifiers[0]].disagreement_reasons(
        replace(records[identifiers[0]], label="occupied")
    )


def test_hand_disagreement_excludes_edge_case_predictions(tmp_path):
    dataset = VisionDataset.create(tmp_path)
    identifiers = dataset.save(
        [hand_sample("clear"), hand_sample("crossing")],
        20_000_000,
        reviewed=True,
    )
    day = dataset.records()[0].local_capture_day

    predictions = scan_model_predictions(
        dataset,
        "hand",
        hand_model=FakeHandModel(),
        hand_context=context(day, validation=True),
    )
    records = {record.sample_id: record for record in dataset.records()}

    reasons = predictions[identifiers[0]].disagreement_reasons(
        records[identifiers[0]]
    )
    assert "model predicts crossing" in reasons[0]
    assert "validation day" in reasons[0]
    assert not predictions[identifiers[1]].disagreement_reasons(
        records[identifiers[1]]
    )
