import json

import cv2
import numpy as np

from src.chess_camera import move_conclusion_evidence
from src.chess_camera.move_conclusion_evidence import (
    OfflineMoveConclusionEvidence,
    analyze_move_conclusion_record,
)
from src.chess_camera.obstruction_ai import (
    ObstructionGateStatus,
    ObstructionResult,
)
from src.chess_camera.reference_move_tracker import ReferenceTrackerUpdate


def test_offline_evidence_saves_six_clear_observations(tmp_path) -> None:
    collector = OfflineMoveConclusionEvidence(tmp_path)
    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    coordinates = np.linspace(80, 160, 9, dtype=np.float32)
    grid = np.stack(np.meshgrid(coordinates, coordinates), axis=2)
    collector.set_context(
        reference=np.zeros((400, 400, 3), dtype=np.uint8),
        camera_grid=grid,
        board_quarter_turns=0,
        fen="8/8/8/8/8/8/4P3/4K2k w - - 0 1",
        model_digest="model",
    )
    for index in range(1, 7):
        observation = frame.copy()
        observation[20:40, 20:40] = index
        collector.observe(
            observation,
            ObstructionResult("clear", 0.1),
            ObstructionGateStatus(
                blocking=index < 4,
                clear_count=min(index, 4),
                clear_duration_ms=(index - 1) * 80,
                observation_gap_ms=80,
                reset_reason=None,
            ),
        )

    assert collector.accept(
        accepted_uci="e2e4",
        post_move_occupied_squares=frozenset({(4, 4), (7, 4), (7, 7)}),
    )
    collector.close()

    records = [path for path in tmp_path.iterdir() if path.is_dir()]
    assert len(records) == 1
    manifest = json.loads(
        (records[0] / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["accepted_uci"] == "e2e4"
    assert manifest["outcome"] == "accepted"
    assert len(manifest["observations"]) == 6
    assert [
        details["gate_clear_count"]
        for details in manifest["observations"]
    ] == [1, 2, 3, 4, 4, 4]
    assert all(
        (records[0] / details["image"]).is_file()
        for details in manifest["observations"]
    )


def test_non_clear_observation_starts_a_new_clear_sequence(tmp_path) -> None:
    collector = OfflineMoveConclusionEvidence(tmp_path)
    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    coordinates = np.linspace(80, 160, 9, dtype=np.float32)
    grid = np.stack(np.meshgrid(coordinates, coordinates), axis=2)
    collector.set_context(
        reference=np.zeros((400, 400, 3), dtype=np.uint8),
        camera_grid=grid,
        board_quarter_turns=0,
        fen="8/8/8/8/8/8/4P3/4K2k w - - 0 1",
        model_digest="model",
    )
    clear = ObstructionGateStatus(True, 1, 0, None, None)
    blocked = ObstructionGateStatus(True, 0, 0, 80, "obstructed")
    collector.observe(frame, ObstructionResult("clear", 0.1), clear)
    collector.observe(frame, ObstructionResult("obstructed", 0.9), blocked)
    collector.observe(frame, ObstructionResult("clear", 0.1), clear)
    collector.tracker_update(
        ReferenceTrackerUpdate(
            "candidate",
            None,
            "candidate",
            decision_details={"uci": "e2e4"},
        )
    )

    assert collector.flush_unresolved("abandoned")
    collector.close()
    record = next(path for path in tmp_path.iterdir() if path.is_dir())
    manifest = json.loads(
        (record / "manifest.json").read_text(encoding="utf-8")
    )
    assert len(manifest["observations"]) == 1


def test_unresolved_candidate_change_is_persisted(tmp_path) -> None:
    collector = OfflineMoveConclusionEvidence(tmp_path)
    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    coordinates = np.linspace(80, 160, 9, dtype=np.float32)
    grid = np.stack(np.meshgrid(coordinates, coordinates), axis=2)
    collector.set_context(
        reference=np.zeros((400, 400, 3), dtype=np.uint8),
        camera_grid=grid,
        board_quarter_turns=0,
        fen="8/8/8/8/8/8/4P3/4K2k w - - 0 1",
        model_digest="model",
    )
    collector.observe(
        frame,
        ObstructionResult("clear", 0.1),
        ObstructionGateStatus(False, 4, 240, 80, None),
    )
    collector.tracker_update(
        ReferenceTrackerUpdate(
            "candidate",
            None,
            "first",
            decision_details={"uci": "e2e3"},
        )
    )
    collector.tracker_update(
        ReferenceTrackerUpdate(
            "candidate",
            None,
            "changed",
            decision_details={"uci": "e2e4"},
        )
    )

    assert collector.flush_unresolved("candidate-changed")
    collector.close()

    record = next(path for path in tmp_path.iterdir() if path.is_dir())
    manifest = json.loads(
        (record / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["outcome"] == "unresolved"
    assert manifest["reason"] == "candidate-changed"
    assert manifest["accepted_uci"] is None
    assert manifest["live_uci_history"] == ["e2e3", "e2e4"]


def test_analyzer_reports_earliest_stable_observation(
    tmp_path,
    monkeypatch,
) -> None:
    record = tmp_path / "record"
    record.mkdir()
    reference = np.zeros((400, 400, 3), dtype=np.uint8)
    assert cv2.imwrite(str(record / "reference.png"), reference)
    observations = []
    for index, value in enumerate((1, 2, 2), start=1):
        image = np.full((400, 400, 3), value, dtype=np.uint8)
        filename = f"observation-{index:02d}.png"
        assert cv2.imwrite(str(record / filename), image)
        observations.append({"observation": index, "image": filename})
    (record / "manifest.json").write_text(
        json.dumps(
            {
                "accepted_uci": "e2e4",
                "pre_move_fen": (
                    "8/8/8/8/8/8/4P3/4K2k w - - 0 1"
                ),
                "reference_image": "reference.png",
                "observations": observations,
            }
        ),
        encoding="utf-8",
    )

    class FakeTracker:
        def __init__(self, **_kwargs) -> None:
            pass

        def set_reference(self, *_args) -> None:
            pass

        def observe(self, frame, *_args, **_kwargs):
            uci = "e2e3" if int(frame[0, 0, 0]) == 1 else "e2e4"
            return ReferenceTrackerUpdate(
                "accepted",
                None,
                "shadow",
                decision_details={"uci": uci},
            )

    monkeypatch.setattr(
        move_conclusion_evidence,
        "ReferenceMoveTracker",
        FakeTracker,
    )

    report = analyze_move_conclusion_record(record)

    assert [item.uci for item in report.conclusions] == [
        "e2e3",
        "e2e4",
        "e2e4",
    ]
    assert report.stable_from_observation == 2
