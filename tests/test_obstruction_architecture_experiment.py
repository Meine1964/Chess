from dataclasses import replace

import numpy as np
import pytest

from src.chess_camera.whole_board_data import StoredCapture


def test_obstruction_split_preserves_reserved_sessions_and_duplicate_images() -> None:
    pytest.importorskip("torch")
    from scripts.experiment_obstruction_architectures import split_captures

    template = StoredCapture(
        capture_id="clear", task="obstruction", image_path="capture.jpg",
        image_sha256="clear", fen_piece_placement=None, requested_fen_piece_placement=None,
        verification_status="verified", training_mask=(), obstruction_label="clear",
        capture_type="diagnostic", captured_at="", frame_timestamp="", session_id="session",
        board_id=1, piece_set_id=1, metadata={},
    )
    rows = []
    for session in range(10):
        clear_id = f"{session}-clear"
        blocked_id = f"{session}-blocked"
        rows.extend((
            replace(template, session_id=str(session), capture_id=clear_id, image_sha256=clear_id),
            replace(template, session_id=str(session), capture_id=blocked_id,
                    image_sha256=blocked_id, obstruction_label="obstructed"),
        ))
    rows[2] = replace(rows[2], image_sha256=rows[0].image_sha256)
    reserved = frozenset({"0-clear"})
    split = split_captures(rows, reserved, 17)
    assert split == split_captures(list(reversed(rows)), reserved, 17)
    assert {row.session_id for row in split["test"]} >= {"0", "1"}
    assert sum(map(len, split.values())) == len(rows)
    groups = [{row.session_id for row in captures} for captures in split.values()]
    assert sum(map(len, groups)) == len(set.union(*groups))


def test_obstruction_scores_unknown_as_blocked_but_not_false_clear() -> None:
    pytest.importorskip("torch")
    from scripts.experiment_obstruction_architectures import count_decisions

    assert count_decisions(
        [0, 0, 0, 1, 1, 1], ["clear", "unknown", "obstructed", "clear", "unknown", "obstructed"],
    ) == {
        "clear_images": 3, "obstructed_images": 3, "false_blocks": 2,
        "false_clears": 1, "unknown_clear": 1, "unknown_obstructed": 1,
    }


@pytest.mark.parametrize("design", ["current", "multiscale"])
def test_obstruction_candidates_export_with_matching_opencv_probabilities(design, tmp_path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from scripts.experiment_obstruction_architectures import _build, _export
    from src.chess_camera.obstruction_ai import prepare_obstruction_input

    images = np.random.default_rng(3).integers(0, 256, (2, 256, 256, 3), dtype=np.uint8)
    inputs = np.stack([prepare_obstruction_input(image) for image in images])
    model, _ = _export(_build(design), tmp_path / "test.onnx", inputs, np.array([0, 1]), images)
    assert 0 < model.predict(images[0]) < 1
