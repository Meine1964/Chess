import json
import sqlite3
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import pytest
import cv2

from src.chess_camera.chess_position import Position, standard_position
from src.chess_camera.chessboard_widget import rotate_square
from src.chess_camera.vision_collection import (
    AiOccupancyCapture, Capture, HandCapture, InterestingSquare,
    InterestingSquareCapture, VisionCollector,
    ai_occupancy_correction_samples, interesting_square_samples,
    occupancy_samples,
)
from src.chess_camera.vision_data import (
    StoredSample, VisionDataset, VisionSample, demonstration_samples, normalize_view,
    display_quarter_turns,
)


def recorded_board():
    image = np.zeros((300, 300, 3), np.uint8)
    image[:, :, 0] = np.arange(300, dtype=np.uint16)[:, None] % 256
    image[:, :, 1] = np.arange(300, dtype=np.uint16)[None, :] % 256
    grid = np.zeros((9, 9, 2), np.float32)
    grid[:, :, 0] = np.linspace(50, 250, 9)[None, :]
    grid[:, :, 1] = np.linspace(50, 250, 9)[:, None]
    return image, grid


def sample(session="session", *, demo=False):
    return VisionSample(
        "occupancy", "empty",
        {"crop": np.zeros((32, 32, 3), np.uint8),
         "valid": np.full((32, 32), 255, np.uint8)},
        {"label_source": "test"}, session, demo,
    )


def test_stored_sample_capture_day_uses_recorded_local_date() -> None:
    record = StoredSample(
        "id",
        "occupancy",
        "empty",
        "empty",
        "session",
        False,
        {},
        True,
        "2026-12-06T00:15:00+01:00",
    )

    assert record.local_capture_day == "2026-12-06"

    with pytest.raises(ValueError, match="UTC offset"):
        replace(record, created_at="2026-12-06T00:15:00").local_capture_day


def test_fixed_training_partition_persists_and_excludes_new_samples(
    tmp_path,
) -> None:
    dataset = VisionDataset.create(tmp_path)
    first_ids = dataset.save(
        [sample("first"), sample("second")],
        20_000_000,
        reviewed=True,
    )
    frozen = frozenset((first_ids[0],))

    assert dataset.freeze_training_partition(
        "occupancy",
        "validation",
        frozen,
    ) == frozen
    dataset.save(
        [sample("current-setup")],
        20_000_000,
        reviewed=True,
    )

    reopened = VisionDataset(tmp_path)
    assert reopened.training_partition_ids(
        "occupancy",
        "validation",
    ) == frozen
    assert reopened.freeze_training_partition(
        "piece-colour",
        "validation",
        frozenset((first_ids[1],)),
    ) == frozenset((first_ids[1],))
    assert reopened.training_partition_ids(
        "piece-colour",
        "validation",
    ) == frozenset((first_ids[1],))
    with pytest.raises(ValueError, match="already assigned"):
        reopened.freeze_training_partition(
            "occupancy",
            "validation",
            frozenset((first_ids[1],)),
        )


@pytest.mark.parametrize("metadata, expected", [
    ({}, None), ({"quarter_turns": True}, None), ({"quarter_turns": 4}, None),
    ({"quarter_turns": 0}, 0), ({"quarter_turns": 2}, 2),
    ({"quarter_turns": 2, "display_orientation": "Unknown"}, None),
    ({"quarter_turns": 2, "display_orientation": "White at left"}, 1),
    ({"quarter_turns": 2, "display_orientation": "invalid"}, None),
])
def test_display_orientation_prefers_explicit_annotation_without_guessing(metadata, expected):
    assert display_quarter_turns(metadata) == expected


def test_hand_orientation_is_retained_for_current_images(tmp_path):
    dataset = VisionDataset.create(tmp_path)
    collector = VisionCollector(dataset, 20_000_000, tmp_path / "control")
    image, grid = recorded_board()
    grid = grid * 0.6 + 60
    try:
        collector.hand(HandCapture(image, grid, False, turns=2))
        collector.hand(HandCapture(image, grid, True, turns=2))
        collector.hand(HandCapture(image, grid, False, turns=1))
        wait_for(lambda: len(dataset.records()) == 3 or collector.failed.is_set())
        assert not collector.failed.is_set()
        records = dataset.records()
        assert [item.metadata["quarter_turns"] for item in records] == [2, 2, 1]
        assert all(
            set(dataset.images(item.sample_id))
            == {"current", "current_valid"}
            for item in records
        )
    finally:
        collector.close(wait=True)


def test_ai_occupancy_corrections_are_unreviewed_and_orientation_safe(tmp_path):
    dataset = VisionDataset.create(tmp_path)
    image, grid = recorded_board()
    logical = (4, 2)
    physical = rotate_square(*logical, 1)
    probabilities = [0.1] * 64
    predictions = [False] * 64
    predictions[physical[0] * 8 + physical[1]] = True
    capture = AiOccupancyCapture(
        image,
        grid,
        tuple(probabilities),
        0.5,
        "model-digest",
        1,
        60,
        tuple(predictions),
    )

    samples = ai_occupancy_correction_samples(
        capture,
        (logical, logical),
        "correction-session",
    )
    dataset.save(samples, 20_000_000)

    records = dataset.records()
    assert len(records) == 1
    assert records[0].label == "empty"
    assert not records[0].reviewed
    assert records[0].metadata["label_strength"] == "unreviewed-correction"
    assert records[0].metadata["algebraic_square"] == "c4"
    assert records[0].metadata["physical_square"] == list(physical)
    assert records[0].metadata["original_prediction"] == "occupied"
    assert records[0].metadata["label_source"] == "user-correction"
    assert records[0].metadata["model_digest"] == "model-digest"
    assert records[0].metadata["model_probability"] == 0.1
    assert records[0].metadata["board_illumination_percent"] == 60
    assert (
        records[0].metadata["prediction_source"]
        == "stabilized-observations"
    )


def test_interesting_square_candidates_have_no_ai_training_label(tmp_path):
    image, grid = recorded_board()
    capture = InterestingSquareCapture(
        image,
        grid,
        2,
        0,
        80,
        0.4,
        "occupancy-model",
        0.75,
        "colour-model",
        (
            InterestingSquare(
                (2, 4),
                0.42,
                0.55,
                0.8,
                0.9,
                0.7,
                0.82,
            ),
        ),
    )

    samples = interesting_square_samples(capture, "session")

    assert len(samples) == 1
    sample = samples[0]
    assert sample.label == "unknown"
    assert sample.metadata["piece_colour"] == "unknown"
    assert sample.metadata["label_strength"] == "unreviewed-candidate"
    assert sample.metadata["source"] == "interesting-square-candidate"
    assert sample.metadata["square_colour"] == "light"
    assert sample.metadata["candidate_priority"] == pytest.approx(0.82)
    assert sample.metadata["board_illumination_percent"] == 80

    dataset = VisionDataset.create(tmp_path)
    collector = VisionCollector(
        dataset,
        20_000_000,
        tmp_path / "control",
    )
    try:
        collector.interesting_squares(capture)
        wait_for(
            lambda: len(dataset.records()) == 1
            or collector.failed.is_set()
        )
        assert not collector.failed.is_set()
        assert dataset.records()[0].label == "unknown"
        assert not dataset.records()[0].reviewed
    finally:
        collector.close(wait=True)


def test_recorded_demo_retains_selected_orientation(tmp_path):
    dataset = VisionDataset.create(tmp_path)
    collector = VisionCollector(dataset, 20_000_000, tmp_path / "control")
    image, grid = recorded_board()
    try:
        collector.recorded_demo(image, grid * 0.6 + 60, turns=2)
        wait_for(lambda: collector.closed.is_set())
        assert not collector.failed.is_set()
        records = dataset.records()
        assert records and all(item.demo for item in records)
        assert all(item.metadata["quarter_turns"] == 2 for item in records)
    finally:
        collector.close(wait=True)


def hand_sample(label="unknown", *, demo=False):
    image = np.full((48, 48, 3), 80, np.uint8)
    mask = np.full((48, 48), 255, np.uint8)
    image[12:36, 12:36] = 0
    mask[12:36, 12:36] = 0
    return VisionSample(
        "hand",
        label,
        {"current": image, "current_valid": mask},
        {},
        "hand",
        demo,
    )


def wait_for(predicate):
    deadline = monotonic() + 10
    while not predicate():
        if monotonic() > deadline:
            pytest.fail("Vision worker did not reach expected state.")
        sleep(0.01)


def test_normalized_board_halo_crop_and_ring_coordinates():
    image, grid = recorded_board()
    view = normalize_view(image, grid, 20)
    assert view.image.shape == (240, 240, 3)
    assert np.array_equal(view.image[40, 40], image[50, 50])
    assert np.array_equal(view.image[200, 200], image[250, 250])
    for row, column in ((0, 0), (3, 4), (7, 7)):
        crop, valid = view.square(row, column)
        assert crop.shape == (40, 40, 3)
        assert valid.shape == (40, 40)
        assert np.all(valid == 255)
        y, x = int((row + 2.5) * 20), int((column + 2.5) * 20)
        assert np.array_equal(crop[20, 20], view.image[y, x])
    ring, mask = view.ring()
    assert np.all(ring[60:180, 60:180] == 0)
    assert np.all(mask[60:180, 60:180] == 0)
    assert mask[50, 50] == 255


def test_normalized_invalid_pixels_and_degenerate_grid():
    image, grid = recorded_board()
    shifted = grid - 80
    view = normalize_view(image, shifted, 20)
    assert view.valid[0, 0] == 0
    assert np.all(view.image[view.valid == 0] == 0)
    with pytest.raises(ValueError, match="nondegenerate"):
        normalize_view(image, np.zeros_like(grid))


def test_normalized_perspective_grid_maps_to_exact_square_coordinates():
    image, grid = recorded_board()
    projective = np.array([
        [0.8, 0.1, 10], [0.05, 0.75, 12], [0.0004, 0.0002, 1],
    ], np.float64)
    distorted = cv2.perspectiveTransform(grid, projective)
    view = normalize_view(image, distorted, 20)
    mapped = cv2.perspectiveTransform(distorted, view.transform)
    expected = grid * 0.8
    assert np.max(np.abs(mapped - expected)) < 0.001


def test_dataset_transaction_hash_review_and_reference_safe_discard(tmp_path):
    dataset = VisionDataset.create(tmp_path)
    identifiers = dataset.save([sample(), sample("second")], 1_000_000)
    dataset.review(identifiers[0], "occupied")
    reloaded = VisionDataset(tmp_path)
    record = next(item for item in reloaded.records() if item.sample_id == identifiers[0])
    assert record.label == "occupied"
    assert record.original_label == "empty"
    assert record.reviewed
    reloaded.discard(sample_id=identifiers[0], reason="test")
    assert reloaded.images(identifiers[1])["crop"].shape == (32, 32, 3)
    with sqlite3.connect(dataset.path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM assets").fetchone()[0] == 2
        columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(assets)")
        }
        assert columns == {"hash", "path", "bytes"}
        asset_paths = {
            role: tmp_path / path
            for role, path in connection.execute(
                "SELECT role, path FROM sample_assets "
                "JOIN assets ON assets.hash = sample_assets.hash "
                "WHERE sample = ?",
                (identifiers[1],),
            ).fetchall()
        }
    assert all(
        path.parent.name == datetime.now().astimezone().date().isoformat()
        for path in asset_paths.values()
    )
    assert asset_paths["crop"].suffix == ".jpg"
    assert asset_paths["valid"].suffix == ".png"
    assert all(path.is_file() for path in asset_paths.values())
    for path in asset_paths.values():
        path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupt"):
        reloaded.images(identifiers[1])


def test_quota_rolls_back_whole_batch_and_missing_drive_is_not_recreated(tmp_path):
    dataset = VisionDataset.create(tmp_path)
    with pytest.raises(OSError, match="quota"):
        dataset.save([sample(), sample()], 1)
    assert dataset.records() == []
    dataset.path.unlink()
    with pytest.raises(sqlite3.Error):
        dataset.save([sample()], 1_000_000)
    assert not dataset.path.exists()


def test_piece_colour_correction_preserves_provenance_and_reopens(tmp_path):
    dataset = VisionDataset.create(tmp_path)
    original = replace(sample(), metadata={
        "piece_colour": "white", "piece_colour_source": "logical-position",
    })
    identifier = dataset.save([original], 1_000_000)[0]
    dataset.review(identifier, "occupied", piece_colour="white")
    accepted = dataset.records()[0]
    assert accepted.metadata["piece_colour_source"] == "logical-position"
    assert "piece_colour_revisions" not in accepted.metadata
    dataset.review(identifier, "occupied", piece_colour="black")
    reopened = VisionDataset(tmp_path)
    stored = reopened.records()[0]
    assert stored.label == "occupied"
    assert stored.original_label == "empty"
    assert stored.metadata["piece_colour"] == "black"
    assert stored.metadata["piece_colour_source"] == "reviewer"
    history = stored.metadata["piece_colour_revisions"]
    assert len(history) == 1
    assert history[0]["previous"] == "white"
    assert history[0]["previous_source"] == "logical-position"
    assert history[0]["label"] == "black"
    assert history[0]["created"]
    reopened.review(identifier, "occupied", piece_colour="black")
    assert reopened.records()[0].metadata["piece_colour_revisions"] == history


@pytest.mark.parametrize("label, colour", [
    ("empty", "white"), ("empty", "black"), ("occupied", "none"),
    ("occupied", "invalid"),
])
def test_invalid_piece_colour_review_does_not_partially_save(tmp_path, label, colour):
    dataset = VisionDataset.create(tmp_path)
    identifier = dataset.save([sample()], 1_000_000)[0]
    before = dataset.records()[0]
    with pytest.raises(ValueError):
        dataset.review(identifier, label, piece_colour=colour)
    assert dataset.records()[0] == before
    with sqlite3.connect(dataset.path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM revisions").fetchone()[0] == 0


def test_hand_review_rejects_piece_colour(tmp_path):
    image, grid = recorded_board()
    _, samples = demonstration_samples(image, grid)
    dataset = VisionDataset.create(tmp_path)
    identifier = dataset.save([samples[-1]], 20_000_000)[0]
    with pytest.raises(ValueError, match="piece colour"):
        dataset.review(identifier, "clear", piece_colour="none")
    assert not dataset.records()[0].reviewed


def test_piece_type_correction_preserves_provenance_and_exports_for_future_training(tmp_path):
    dataset = VisionDataset.create(tmp_path)
    identifier = dataset.save([replace(sample(), label="occupied", metadata={
        "piece_colour": "white", "piece_type": "queen",
        "piece_type_source": "logical-position",
    })], 1_000_000)[0]
    dataset.review(identifier, "occupied", piece_type="queen")
    assert dataset.records()[0].metadata["piece_type_source"] == "logical-position"
    dataset.review(identifier, "occupied", piece_type="rook")
    stored = VisionDataset(tmp_path).records()[0]
    history = stored.metadata["piece_type_revisions"]
    assert history[0]["previous"] == "queen"
    assert history[0]["previous_source"] == "logical-position"
    assert history[0]["label"] == "rook" and history[0]["created"]
    assert stored.metadata["piece_type_source"] == "reviewer"
    dataset.review(identifier, "occupied", piece_type="rook")
    assert dataset.records()[0].metadata["piece_type_revisions"] == history
    before_invalid = dataset.records()
    with pytest.raises(ValueError, match="Conflicting"):
        dataset.review(identifier, "empty")
    assert dataset.records() == before_invalid
    destination = tmp_path / "manifest.jsonl"
    dataset.export_manifest(destination)
    exported = json.loads(destination.read_text())
    assert exported["metadata"]["piece_type"] == "rook"
    assert exported["metadata"]["piece_type_revisions"] == history
    assert exported["training_targets"] == {"occupancy": True}
    assert "piece_type" not in exported["square_inputs"]


@pytest.mark.parametrize("label, piece_type", [
    ("empty", "king"), ("occupied", "none"), ("occupied", "dragon"),
])
def test_invalid_type_corrections_roll_back_all_outputs(tmp_path, label, piece_type):
    dataset = VisionDataset.create(tmp_path)
    identifier = dataset.save([sample()], 1_000_000)[0]
    before = dataset.records()
    with pytest.raises(ValueError):
        dataset.review(identifier, label, piece_colour="unknown", piece_type=piece_type)
    assert dataset.records() == before
    with sqlite3.connect(dataset.path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM revisions").fetchone()[0] == 0


def test_hand_piece_type_rejection_rolls_back_current_review(tmp_path):
    dataset = VisionDataset.create(tmp_path)
    identifier = dataset.save([hand_sample()], 1_000_000)[0]
    before = dataset.records()
    with pytest.raises(ValueError, match="piece type"):
        dataset.review(identifier, "clear", piece_type="king")
    assert dataset.records() == before


def test_current_only_hand_targets_and_manifest(tmp_path):
    dataset = VisionDataset.create(tmp_path)
    identifiers = dataset.save([
        hand_sample("clear"),
        hand_sample("crossing"),
        hand_sample(),
        replace(hand_sample("clear"), demo=True),
    ], 1_000_000)
    eligible = {
        item.sample_id: item
        for item in dataset.records(training_only=True)
    }
    assert set(eligible) == set(identifiers[:2])
    assert all(
        item.training_targets == {"current_obstruction": True}
        for item in eligible.values()
    )
    destination = tmp_path / "manifest.jsonl"
    dataset.export_manifest(destination)
    exported = {
        row["id"]: row
        for row in map(json.loads, destination.read_text().splitlines())
    }
    assert set(exported[identifiers[0]]["assets"]) == {
        "current",
        "current_valid",
    }
    assert exported[identifiers[0]]["training_targets"] == {
        "current_obstruction": True
    }
    assert "baseline_id" not in exported[identifiers[0]]


def test_hand_asset_validation_and_current_corruption(tmp_path):
    dataset = VisionDataset.create(tmp_path)
    unexpected = hand_sample()
    unexpected.images["baseline"] = np.zeros((48, 48, 3), np.uint8)
    with pytest.raises(ValueError, match="roles"):
        dataset.save([unexpected], 1_000_000)
    identifier = dataset.save([hand_sample("clear")], 1_000_000)[0]
    with sqlite3.connect(dataset.path) as connection:
        current_path = tmp_path / connection.execute(
            "SELECT path FROM assets WHERE hash=(SELECT hash FROM sample_assets "
            "WHERE sample=? AND role='current')", (identifier,),
        ).fetchone()[0]
    current_path.write_bytes(b"bad current image")
    with pytest.raises(ValueError, match="Corrupt"):
        dataset.images(identifier)


def test_dataset_identity_rejects_replaced_database(tmp_path):
    old = VisionDataset.create(tmp_path)
    old.path.unlink()
    new = VisionDataset.create(tmp_path)
    assert new.identity != old.identity
    with pytest.raises(ValueError, match="identity"):
        old.records()


def test_dataset_rejects_legacy_schema_and_colour_png_paths(tmp_path):
    dataset = VisionDataset.create(tmp_path)
    identifier = dataset.save([sample()], 1_000_000)[0]
    with sqlite3.connect(dataset.path) as connection:
        jpeg_path = tmp_path / connection.execute(
            "SELECT path FROM assets WHERE hash=("
            "SELECT hash FROM sample_assets WHERE sample=? AND role='crop')",
            (identifier,),
        ).fetchone()[0]
        png_path = jpeg_path.with_suffix(".png")
        jpeg_path.rename(png_path)
        connection.execute(
            "UPDATE assets SET path=? WHERE path=?",
            (str(png_path.relative_to(tmp_path)), str(jpeg_path.relative_to(tmp_path))),
        )
    with pytest.raises(ValueError, match="format"):
        dataset.images(identifier)
    with sqlite3.connect(dataset.path) as connection:
        connection.execute("UPDATE dataset SET version=2")
    with pytest.raises(ValueError, match="Unsupported"):
        VisionDataset(tmp_path)


def test_recorded_demos_are_excluded_even_after_manual_label_review(tmp_path):
    image, grid = recorded_board()
    view, samples = demonstration_samples(image, grid)
    assert view.image.shape == (1200, 1200, 3)
    assert len(samples) == 8
    assert sum(item.kind == "occupancy" for item in samples) == 6
    dataset = VisionDataset.create(tmp_path)
    identifiers = dataset.save(samples, 20_000_000)
    dataset.review(identifiers[0], "occupied")
    assert dataset.records(training_only=True) == []
    hand = [item for item in dataset.records() if item.kind == "hand"]
    assert any(item.metadata["synthetic_overlay"] for item in hand)
    for item in hand:
        images = dataset.images(item.sample_id)
        assert images["current"].shape == (512, 512, 3)
        assert images["current_valid"].shape == (512, 512)
        assert np.max(images["current"][140:372, 140:372]) <= 3


@pytest.mark.parametrize("turns", range(4))
def test_occupancy_sampling_stores_empty_source_and_occupied_destination(turns):
    image, grid = recorded_board()
    before: Position = {(6, 0): "P", (6, 1): "P", (7, 4): "K", (0, 4): "k"}
    after = {**before, (4, 0): "P"}
    del after[(6, 0)]
    capture = Capture(
        image,
        grid,
        after,
        before,
        turns,
        "game",
        "move",
        light_square_parity=turns % 2,
    )
    samples = occupancy_samples(capture, "session", 1)
    assert len(samples) == 2
    by_square = {
        sample.metadata["algebraic_square"]: sample for sample in samples
    }
    assert by_square["a2"].label == "empty"
    assert by_square["a2"].metadata["piece_colour"] == "none"
    assert by_square["a4"].label == "occupied"
    assert by_square["a4"].metadata["piece_colour"] == "white"
    assert by_square["a4"].metadata["piece_type"] == "pawn"
    assert by_square["a4"].metadata["square_colour"] == "light"
    # A same-square identity change is not a one-piece relocation.
    capture = replace(capture, previous={(4, 0): "p"}, position={(4, 0): "P"})
    assert occupancy_samples(capture, "session", 2) == []


def test_initial_position_snapshot_records_all_squares_and_piece_types():
    image, grid = recorded_board()
    position = standard_position()
    capture = Capture(
        image,
        grid,
        position,
        position,
        0,
        "game",
        "move",
        full_position_snapshot=True,
        projector_state="black",
        board_illumination_percent=35,
    )
    samples = occupancy_samples(capture, "session", 50)
    assert len(samples) == 64
    assert sum(item.label == "empty" for item in samples) == 32
    assert sum(item.label == "occupied" for item in samples) == 32
    assert {
        item.metadata["piece_type"]
        for item in samples
        if item.label == "occupied"
    } == {"king", "queen", "rook", "bishop", "knight", "pawn"}
    for item in samples:
        assert item.metadata["piece_type_source"] == "logical-position"
        assert item.metadata["label_strength"] == "weak"
        assert item.metadata["full_position_snapshot"] is True
        assert item.metadata["projector_state"] == "black"
        assert item.metadata["board_illumination_percent"] == 35


def test_accepted_move_saves_immediately(tmp_path):
    dataset = VisionDataset.create(tmp_path / "data")
    collector = VisionCollector(dataset, 20_000_000, tmp_path / "control")
    image, grid = recorded_board()
    first = Capture(image, grid, {(4, 0): "P"}, {(6, 0): "P"},
                    0, "game", "first")
    try:
        collector.accepted(first)
        wait_for(lambda: collector.jobs.unfinished_tasks == 0)
        records = dataset.records()
        assert len(records) == 2
        assert {item.label for item in records} == {"empty", "occupied"}
        assert {item.metadata["move"] for item in records} == {"first"}
        assert {
            item.metadata["algebraic_square"] for item in records
        } == {"a2", "a4"}
        collector.accepted(replace(
            first, previous=first.position, position={(3, 0): "P"},
            move_id="second", finished=True,
        ))
        wait_for(lambda: collector.jobs.unfinished_tasks == 0)
        records = dataset.records()
        assert len(records) == 4
        assert {item.metadata["move"] for item in records} == {"first", "second"}
    finally:
        collector.close(wait=True)


def test_correction_discards_stored_session_without_quarantine(tmp_path):
    dataset = VisionDataset.create(tmp_path / "data")
    collector = VisionCollector(dataset, 20_000_000, tmp_path / "control")
    image, grid = recorded_board()
    first = Capture(image, grid, {(4, 0): "P"}, {(6, 0): "P"},
                    0, "game", "first")
    try:
        collector.accepted(first)
        collector.accepted(replace(
            first, previous=first.position, position={(3, 0): "P"}, move_id="second",
        ))
        wait_for(lambda: collector.jobs.unfinished_tasks == 0)
        assert dataset.records()
        old_session = collector.session
        collector.invalidate("reconciliation")
        wait_for(lambda: collector.session != old_session)
        assert dataset.records() == []
        assert not collector.journal.exists()
    finally:
        collector.close(wait=True)


def test_worker_failure_is_explicit_and_never_escapes_into_gameplay(tmp_path):
    dataset = VisionDataset.create(tmp_path / "data")
    collector = VisionCollector(dataset, 1, tmp_path / "control")
    image, grid = recorded_board()
    collector.recorded_demo(image, grid)
    wait_for(collector.closed.is_set)
    assert collector.failed.is_set()
    assert not collector.active
    assert "quota" in collector.messages.get_nowait()
    assert dataset.records() == []
    collector.close(wait=True)


def test_correction_after_pause_still_discards_that_sessions_samples(tmp_path):
    dataset = VisionDataset.create(tmp_path / "data")
    collector = VisionCollector(dataset, 20_000_000, tmp_path / "control")
    dataset.save([sample(collector.session)], 1_000_000)
    collector.close(wait=True)
    collector.invalidate("late correction")
    wait_for(collector.closed.is_set)
    assert dataset.records() == []
    assert not collector.journal.exists()
    collector.close(wait=True)


def test_unavailable_drive_keeps_durable_deletion_intent_until_reopened(tmp_path):
    root = tmp_path / "data"
    control = tmp_path / "control"
    dataset = VisionDataset.create(root)
    collector = VisionCollector(dataset, 20_000_000, control)
    dataset.save([sample(collector.session)], 1_000_000)
    collector.close(wait=True)
    unavailable = root / "unmounted.sqlite3"
    dataset.path.rename(unavailable)
    collector.invalidate("correction while disconnected")
    wait_for(collector.closed.is_set)
    assert collector.journal.exists()
    assert not dataset.path.exists()
    unavailable.rename(dataset.path)
    replacement = VisionCollector(VisionDataset(root), 20_000_000, control)
    try:
        wait_for(lambda: not replacement.journal.exists())
        assert dataset.records() == []
    finally:
        replacement.close(wait=True)


def test_invalidation_prevents_queued_old_history_from_reentering_dataset(tmp_path):
    dataset = VisionDataset.create(tmp_path / "data")
    collector = VisionCollector(dataset, 20_000_000, tmp_path / "control")
    image, grid = recorded_board()
    first = Capture(image, grid, {(4, 0): "P"}, {(6, 0): "P"},
                    0, "game", "first")
    try:
        collector.accepted(first)
        collector.invalidate("history repair")
        wait_for(lambda: collector.jobs.unfinished_tasks == 0)
        collector.accepted(replace(
            first, previous=first.position, position={(3, 0): "P"}, move_id="second",
        ))
        wait_for(lambda: collector.jobs.unfinished_tasks == 0)
        records = dataset.records()
        assert len(records) == 2
        assert {item.metadata["move"] for item in records} == {"second"}
    finally:
        collector.close(wait=True)


def test_end_game_preserves_saved_examples(tmp_path):
    dataset = VisionDataset.create(tmp_path / "data")
    collector = VisionCollector(dataset, 20_000_000, tmp_path / "control")
    image, grid = recorded_board()
    first = Capture(image, grid, {(4, 0): "P"}, {(6, 0): "P"},
                    0, "game", "first")
    try:
        collector.accepted(first)
        second = replace(
            first, previous=first.position, position={(3, 0): "P"}, move_id="second",
        )
        collector.accepted(second)
        collector.end_game()
        wait_for(lambda: collector.jobs.unfinished_tasks == 0)
        assert len(dataset.records()) == 4
    finally:
        collector.close(wait=True)


def test_dataset_cannot_use_diagnostic_retention_tree(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="outside diagnostics"):
        VisionDataset.create(tmp_path / "diagnostics" / "dataset")
    assert not (tmp_path / "diagnostics").exists()


def test_square_input_export_includes_only_square_colour(tmp_path):
    dataset = VisionDataset.create(tmp_path)
    samples = [
        replace(sample(), metadata={"square_colour": "light"}),
        replace(sample(), metadata={"square_colour": "dark"}),
        sample(),
        replace(sample(), metadata={"square_colour": "invalid"}),
        hand_sample(),
    ]
    dataset.save(samples, 1_000_000)
    before = dataset.records()
    destination = tmp_path / "manifest.jsonl"
    dataset.export_manifest(destination)
    rows = [json.loads(line) for line in destination.read_text().splitlines()]
    assert [row["square_inputs"] for row in rows] == [
        {"schema_version": 3, "square_colour": "light"},
        {"schema_version": 3, "square_colour": "dark"},
        {"schema_version": 3, "square_colour": "unknown"},
        {"schema_version": 3, "square_colour": "unknown"},
        None,
    ]
    assert VisionDataset(tmp_path).records() == before


def test_square_colour_input_correction_preserves_outputs_and_rejects_other_fields(tmp_path):
    dataset = VisionDataset.create(tmp_path)
    identifiers = dataset.save([replace(sample(), metadata={
        "square_colour": "dark", "piece_colour": "none",
    }), sample()], 1_000_000)
    before = dataset.records()
    result = dataset.review_input(identifiers[0], "square_colour", "light")
    stored, other = VisionDataset(tmp_path).records()
    assert result == stored.metadata
    assert stored.metadata["square_colour"] == "light"
    assert stored.metadata["input_sources"]["square_colour"] == "reviewer"
    assert stored.metadata["input_revisions"][-1]["previous"] == "dark"
    assert stored.label == before[0].label and not stored.reviewed
    assert stored.original_label == before[0].original_label
    assert stored.metadata["piece_colour"] == "none"
    assert other == before[1]
    with sqlite3.connect(dataset.path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM revisions").fetchone()[0] == 0
    unchanged = dataset.records()
    with pytest.raises(ValueError, match="Invalid input"):
        dataset.review_input(identifiers[0], "square_colour", "green")
    with pytest.raises(ValueError, match="Invalid input"):
        dataset.review_input(identifiers[0], "square_location", "h1")  # type: ignore[arg-type]
    assert dataset.records() == unchanged


def test_hand_observations_reject_input_edits(tmp_path):
    dataset = VisionDataset.create(tmp_path)
    identifier = dataset.save([hand_sample("clear")], 1_000_000)[0]
    before = dataset.records()
    with pytest.raises(ValueError, match="Only occupancy"):
        dataset.review_input(identifier, "square_colour", "light")
    assert dataset.records() == before


def test_hand_transitions_and_stillness_release_remain_reviewable(tmp_path):
    dataset = VisionDataset.create(tmp_path / "data")
    collector = VisionCollector(dataset, 20_000_000, tmp_path / "control")
    image, grid = recorded_board()
    image = np.pad(image, ((0, 10), (0, 10), (0, 0)))
    try:
        collector.hand(HandCapture(image, grid, False))
        collector.hand(HandCapture(image, grid, True))
        collector.hand(HandCapture(image, grid, False, uncertain=True))
        wait_for(lambda: collector.jobs.unfinished_tasks == 0)
        records = dataset.records()
        assert {item.label for item in records} == {"clear", "crossing", "unknown"}
        uncertain = next(item for item in records if item.label == "unknown")
        assert uncertain.metadata["stillness_release"] is True
        assert all(item.metadata["label_strength"] == "weak" for item in records)
        assert all(
            set(dataset.images(item.sample_id))
            == {"current", "current_valid"}
            for item in records
        )
    finally:
        collector.close(wait=True)


def test_hand_collection_explicitly_rejects_insufficient_halo(tmp_path):
    dataset = VisionDataset.create(tmp_path / "data")
    collector = VisionCollector(dataset, 20_000_000, tmp_path / "control")
    image, grid = recorded_board()
    collector.hand(HandCapture(image, grid, False))
    wait_for(collector.closed.is_set)
    assert collector.failed.is_set()
    assert "99% edge coverage" in collector.messages.get_nowait()
    assert dataset.records() == []
    collector.close(wait=True)


def test_hand_collection_keeps_current_observations_and_deduplicates_state(tmp_path):
    dataset = VisionDataset.create(tmp_path / "data")
    collector = VisionCollector(dataset, 20_000_000, tmp_path / "control")
    image, grid = recorded_board()
    image = np.pad(image, ((10, 10), (10, 10), (0, 0)))
    grid = grid + 10
    try:
        collector.hand(HandCapture(image, grid, True))
        wait_for(lambda: collector.jobs.unfinished_tasks == 0)
        first = dataset.records()[0]
        assert first.label == "crossing"
        assert first.training_targets["current_obstruction"]
        collector.hand(HandCapture(image, grid, True))
        wait_for(lambda: collector.jobs.unfinished_tasks == 0)
        assert len(dataset.records()) == 1
        collector.hand(HandCapture(image, grid, False))
        wait_for(lambda: collector.jobs.unfinished_tasks == 0)
        collector.hand(HandCapture(image, grid + 1, True))
        wait_for(lambda: collector.jobs.unfinished_tasks == 0)
        records = dataset.records()
        assert len(records) == 3
        assert records[-1].label == "crossing"
        collector.hand(HandCapture(image, grid + 1, False))
        collector.hand(HandCapture(image[:280, :280], grid + 1, False))
        collector.hand(HandCapture(image, grid + 1, True))
        wait_for(lambda: collector.jobs.unfinished_tasks == 0)
        assert dataset.records()[-1].label == "crossing"
        assert not collector.failed.is_set()
    finally:
        collector.close(wait=True)


def test_timed_hand_collection_suppresses_unchanged_observations(tmp_path):
    dataset = VisionDataset.create(tmp_path / "data")
    collector = VisionCollector(dataset, 20_000_000, tmp_path / "control")
    image, grid = recorded_board()
    image = np.pad(image, ((10, 10), (10, 10), (0, 0)))
    grid = grid + 10
    try:
        timed = HandCapture(
            image,
            grid,
            False,
            uncertain=True,
            deduplicate=False,
        )
        collector.hand(timed)
        wait_for(lambda: collector.jobs.unfinished_tasks == 0)
        assert len(dataset.records()) == 1

        collector.hand(timed)
        wait_for(lambda: collector.jobs.unfinished_tasks == 0)
        assert len(dataset.records()) == 1

        changed = image.copy()
        changed[60:100, 60:100] = 255
        collector.hand(replace(timed, frame=changed))
        wait_for(lambda: collector.jobs.unfinished_tasks == 0)
        assert len(dataset.records()) == 2
    finally:
        collector.close(wait=True)


def test_hand_collection_records_model_edge_case_metadata(tmp_path):
    dataset = VisionDataset.create(tmp_path / "data")
    collector = VisionCollector(dataset, 20_000_000, tmp_path / "control")
    image, grid = recorded_board()
    image = np.pad(image, ((10, 10), (10, 10), (0, 0)))
    grid = grid + 10
    try:
        collector.hand(HandCapture(
            image,
            grid,
            False,
            uncertain=True,
            deduplicate=False,
            model_probability=0.52,
            edge_case_candidate=True,
        ))
        wait_for(lambda: collector.jobs.unfinished_tasks == 0)
        stored = dataset.records()[0]
        assert stored.label == "unknown"
        assert stored.metadata["hand_ai_probability"] == 0.52
        assert stored.metadata["edge_case_candidate"] is True
    finally:
        collector.close(wait=True)
