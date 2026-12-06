import numpy as np
import torch

from scripts.directml_training import (
    VISION_ARCHITECTURES,
    BinaryVisionNet,
    parameter_count,
)
from scripts.compare_vision_models import (
    _comparison_configuration,
    _load_progress,
    _update_eligibility,
    _write_progress,
)
from scripts.train_occupancy_detector import (
    OccupancyDataset,
    candidate_preserves_deployed_quality,
    choose_historical_validation_ids,
    prepare_occupancy_samples,
)
from scripts.train_hand_detector import (
    HandDataset,
    prepare_hand_samples,
)
from scripts.train_piece_colour_detector import (
    candidate_preserves_deployed_piece_colour_quality,
    choose_historical_piece_colour_validation_ids,
)
from src.chess_camera.occupancy_ai import OccupancyMetrics
from src.chess_camera.piece_colour_ai import PieceColourMetrics
from src.chess_camera.vision_data import StoredSample, VisionDataset, VisionSample


def test_historical_validation_uses_complete_oldest_sessions() -> None:
    records = [
        StoredSample(
            f"{day}-{session}-{label}-{index}",
            "occupancy",
            label,
            label,
            session,
            False,
            {},
            True,
            f"{day}T12:00:00+01:00",
        )
        for day, sessions in (
            ("2026-12-05", ("old-a", "old-b", "old-c", "old-d")),
            ("2026-12-06", ("current",)),
        )
        for session in sessions
        for label in ("empty", "occupied")
        for index in range(4)
    ]

    validation_ids = choose_historical_validation_ids(records)
    validation = [
        record for record in records if record.sample_id in validation_ids
    ]

    assert validation
    assert {record.local_capture_day for record in validation} == {"2026-12-05"}
    validation_sessions = {record.session_id for record in validation}
    assert all(
        (record.session_id in validation_sessions)
        == (record.sample_id in validation_ids)
        for record in records
        if record.local_capture_day == "2026-12-05"
    )
    assert all(
        record.sample_id not in validation_ids
        for record in records
        if record.local_capture_day == "2026-12-06"
    )


def test_candidate_quality_gate_rejects_material_regression() -> None:
    deployed = OccupancyMetrics(0.9, 0.9, 0.10, 0.10, 0.90)

    assert candidate_preserves_deployed_quality(
        OccupancyMetrics(0.9, 0.9, 0.11, 0.11, 0.89),
        deployed,
    )
    assert not candidate_preserves_deployed_quality(
        OccupancyMetrics(0.9, 0.9, 0.13, 0.11, 0.89),
        deployed,
    )
    assert not candidate_preserves_deployed_quality(
        OccupancyMetrics(0.9, 0.9, 0.10, 0.14, 0.87),
        deployed,
    )


def test_historical_piece_colour_validation_uses_oldest_sessions() -> None:
    records = [
        StoredSample(
            f"{day}-{session}-{colour}-{index}",
            "occupancy",
            "occupied",
            "occupied",
            session,
            False,
            {"piece_colour": colour},
            True,
            f"{day}T12:00:00+01:00",
        )
        for day, sessions in (
            ("2026-12-05", ("old-a", "old-b", "old-c", "old-d")),
            ("2026-12-06", ("current",)),
        )
        for session in sessions
        for colour in ("white", "black")
        for index in range(4)
    ]

    validation_ids = choose_historical_piece_colour_validation_ids(records)
    validation = [
        record for record in records if record.sample_id in validation_ids
    ]

    assert validation
    assert {record.local_capture_day for record in validation} == {"2026-12-05"}
    validation_sessions = {record.session_id for record in validation}
    assert all(
        (record.session_id in validation_sessions)
        == (record.sample_id in validation_ids)
        for record in records
        if record.local_capture_day == "2026-12-05"
    )
    assert all(
        record.sample_id not in validation_ids
        for record in records
        if record.local_capture_day == "2026-12-06"
    )


def test_piece_colour_quality_gate_rejects_material_regression() -> None:
    deployed = PieceColourMetrics(0.9, 0.9, 0.90, 0.95, 0.90)

    assert candidate_preserves_deployed_piece_colour_quality(
        PieceColourMetrics(0.9, 0.9, 0.89, 0.94, 0.89),
        deployed,
    )
    assert not candidate_preserves_deployed_piece_colour_quality(
        PieceColourMetrics(0.9, 0.9, 0.87, 0.95, 0.90),
        deployed,
    )
    assert not candidate_preserves_deployed_piece_colour_quality(
        PieceColourMetrics(0.9, 0.9, 0.90, 0.92, 0.90),
        deployed,
    )
    assert not candidate_preserves_deployed_piece_colour_quality(
        PieceColourMetrics(0.9, 0.9, 0.90, 0.95, 0.87),
        deployed,
    )


def test_candidate_vision_networks_preserve_binary_batch_contract() -> None:
    counts = {}
    inputs = torch.zeros((3, 4, 128, 128), dtype=torch.float32)

    for architecture in VISION_ARCHITECTURES:
        model = BinaryVisionNet(4, architecture).eval()
        outputs = model(inputs)
        counts[architecture] = parameter_count(model)

        assert outputs.shape == (3,)

    assert counts["baseline"] > counts["compact-gap"] > counts["micro-gap"]
    assert counts["compact-gap"] < counts["baseline"] * 0.02
    assert counts["micro-gap"] < counts["baseline"] * 0.01


def test_candidate_must_not_train_longer_than_baseline() -> None:
    baseline = {
        "task": "occupancy",
        "architecture": "baseline",
        "balanced_accuracy": 0.90,
        "false_positive_rate": 0.05,
        "median_ms": 10.0,
        "training_seconds": 100.0,
    }
    faster = {
        "task": "occupancy",
        "architecture": "compact-gap",
        "balanced_accuracy": 0.89,
        "false_positive_rate": 0.06,
        "median_ms": 5.0,
        "training_seconds": 99.0,
    }
    slower = {
        "task": "occupancy",
        "architecture": "micro-gap",
        "balanced_accuracy": 0.89,
        "false_positive_rate": 0.06,
        "median_ms": 4.0,
        "training_seconds": 101.0,
    }

    _update_eligibility([baseline, faster, slower])

    assert faster["eligible_substitute"] is True
    assert slower["eligible_substitute"] is False


def test_comparison_progress_requires_identical_configuration(
    tmp_path,
) -> None:
    configuration = {
        "architectures": ["baseline", "compact-gap"],
        "seed": 1964,
        "warmups": 1,
        "repetitions": 3,
        "epochs": {"occupancy": 1, "piece-colour": 1, "hand": 1},
    }
    rows = [{
        "task": "occupancy",
        "architecture": "baseline",
    }]
    model_path = tmp_path / "occupancy" / "baseline.onnx"
    model_path.parent.mkdir()
    model_path.write_bytes(b"model")
    _write_progress(tmp_path, configuration, rows)

    assert _load_progress(tmp_path, configuration) == rows
    changed = {**configuration, "seed": 1965}
    assert _load_progress(tmp_path, changed) == []


def test_comparison_configuration_records_task_partitioning() -> None:
    configuration = _comparison_configuration(
        ("baseline",),
        seed=1964,
        warmups=1,
        repetitions=3,
        epoch_overrides={"occupancy": 1},
    )

    assert configuration["partition_grouping"] == {
        "occupancy": "fixed-historical-validation",
        "piece-colour": "fixed-historical-validation",
        "hand": "local-capture-day",
    }


def test_prepared_occupancy_samples_are_loaded_only_once(
    tmp_path,
    monkeypatch,
):
    dataset = VisionDataset.create(tmp_path)
    crop = np.full((64, 64, 3), 127, np.uint8)
    valid = np.full((64, 64), 255, np.uint8)
    dataset.save(
        [
            VisionSample(
                "occupancy",
                "occupied",
                {"crop": crop, "valid": valid},
                {},
                "session",
            )
        ],
        20_000_000,
        reviewed=True,
    )
    records = dataset.records(training_only=True)
    original_images = dataset.images
    calls = 0

    def counted_images(sample_id, *, roles=None):
        nonlocal calls
        calls += 1
        return original_images(sample_id, roles=roles)

    monkeypatch.setattr(dataset, "images", counted_images)

    prepared = prepare_occupancy_samples(dataset, records)
    training = OccupancyDataset(prepared, records)
    first = training[0]
    second = training[0]

    assert calls == 1
    assert first[0].dtype == torch.uint8
    assert first[0].shape == (4, 128, 128)
    assert first[1].item() == 1.0
    assert torch.equal(first[0], second[0])


def test_prepared_hand_samples_are_loaded_only_once(
    tmp_path,
    monkeypatch,
):
    dataset = VisionDataset.create(tmp_path)
    current = np.full((256, 256, 3), 127, np.uint8)
    current_valid = np.full((256, 256), 255, np.uint8)
    dataset.save(
        [
            VisionSample(
                "hand",
                "crossing",
                {
                    "current": current,
                    "current_valid": current_valid,
                },
                {},
                "session",
            )
        ],
        20_000_000,
        reviewed=True,
    )
    records = dataset.records(training_only=True)
    original_images = dataset.images
    calls = 0

    def counted_images(sample_id, *, roles=None):
        nonlocal calls
        calls += 1
        return original_images(sample_id, roles=roles)

    monkeypatch.setattr(dataset, "images", counted_images)

    prepared = prepare_hand_samples(dataset, records)
    training = HandDataset(prepared, records)
    first = training[0]
    second = training[0]

    assert calls == 1
    assert first[0].dtype == torch.uint8
    assert first[0].shape == (4, 128, 128)
    assert first[1].item() == 1.0
    assert torch.equal(first[0], second[0])
