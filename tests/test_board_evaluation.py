import json

import cv2
import numpy as np
import pytest

from src.chess_camera import board_evaluation as evaluation
from src.chess_camera.board_recognition import BoardProbabilities


def _workspace(root, *, partial=False):
    grid = [[[26 + 8 * column, 26 + 8 * row] for column in range(9)] for row in range(9)]
    cases = []
    for name, split, shade in (("a", "dev", 20), ("b", "blind", 40)):
        image = np.full((120, 120, 3), shade, np.uint8)
        assert cv2.imwrite(str(root / f"{name}.png"), image)
        case = {
            "id": name, "session": name, "split": split, "condition": "clean",
            "image": f"{name}.png", "fen": "8/8/8/3p4/4P3/8/8/8",
        }
        if not partial:
            case["grid"] = grid
        cases.append(case)
    stress = dict(cases[0], id="a-stress", condition="stress", source_id="a")
    if not partial:
        stress["grid"] = [[[x + 1, y] for x, y in row] for row in grid]
    cases.append(stress)
    manifest = {"version": "fixture-v1", "cases": cases}
    (root / "benchmark.json").write_text(json.dumps(manifest), encoding="utf-8")
    folder = root / "artifacts"
    folder.mkdir()
    for name in evaluation.CANDIDATES[:2]:
        (folder / f"{name}.onnx").write_bytes(name.encode())
        (folder / f"{name}.json").write_text('{"seed": 17}', encoding="utf-8")
    return manifest


class _Model:
    calls = []

    def __init__(self, path, *, measure_inference):
        assert measure_inference
        self.path = path
        self.last_inference_ms = 0.125

    def predict(self, canonical):
        self.calls.append((self.path.stem, canonical.shape))
        occupancy = np.zeros((8, 8), np.float32)
        occupancy[0, 0] = 0.9
        occupancy[4, 4] = 0.5
        white = np.ones((8, 8), np.float32)
        return BoardProbabilities(occupancy, white)


@pytest.fixture
def benchmark_model(monkeypatch):
    _Model.calls = []
    monkeypatch.setattr(evaluation, "BoardRecognitionModel", _Model)
    monkeypatch.setattr(evaluation, "WARMUP", 2)
    monkeypatch.setattr(evaluation, "SAMPLES", 4)
    return _Model


def test_full_run_rounds_accuracy_and_atomic_failure(tmp_path, benchmark_model):
    _workspace(tmp_path)
    (tmp_path / "pilot-report.json").write_text('{"results": {"A-control": {}}}', encoding="utf-8")
    messages = []
    results = evaluation.evaluate(tmp_path, progress=messages.append)
    control, mild = evaluation.CANDIDATES[:2]
    row = results["rows"][control]
    assert results == evaluation.load_results(tmp_path)
    assert results["pilot"]["protocol"].startswith("PyTorch pilot")
    assert evaluation.row_status(tmp_path, control, results) == "current"
    assert evaluation.row_status(tmp_path, evaluation.CANDIDATES[2], results) == "unavailable"
    timed = [message.split()[2].rstrip(",") for message in messages if "timing round" in message]
    assert timed == [control, mild, mild, control, control, mild]
    assert row["timing"]["samples"] == 12
    assert row["timing"]["scope"] == "complete"
    assert row["timing"]["inference_p95_ms"] == pytest.approx(0.125)
    assert all(shape[0] == shape[1] > 120 for _, shape in benchmark_model.calls)
    clean = row["accuracy"]["dev"]["clean"]
    assert (clean["exact_boards"], clean["false_empty"], clean["false_occupied"], clean["uncertain"]) == (0, 1, 1, 1)
    assert (clean["colour_correct"], clean["colour_scored"], clean["occupied_squares"]) == (1, 2, 2)
    assert clean["sessions"]["a"]["squares"] == 64
    assert row["accuracy"]["dev"]["stress"]["boards"] == 1
    assert row["accuracy"]["blind"]["clean"]["boards"] == 1

    before = (tmp_path / "results.json").read_bytes()

    def abort(message):
        if message.startswith("Verifying benchmark"):
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        evaluation.evaluate(tmp_path, control, progress=abort)
    assert (tmp_path / "results.json").read_bytes() == before
    assert not list(tmp_path.glob(".results-*.tmp"))
    diagnostic = evaluation.evaluate(tmp_path, control)
    assert diagnostic["rows"][control]["comparison_id"] is None
    assert evaluation.recommend(tmp_path, diagnostic) == results["recommendation"]
    (tmp_path / f"artifacts/{control}.json").write_text("{}", encoding="utf-8")
    assert evaluation.row_status(tmp_path, control, results) == "stale"
    assert "current all-row" in evaluation.recommend(tmp_path, results)["reason"]


def test_partial_diagnostic_and_split_leakage(tmp_path, benchmark_model):
    manifest = _workspace(tmp_path, partial=True)
    mask = [square not in (0, 36) for square in range(64)]
    manifest["cases"][0]["review_mask"] = mask
    manifest["cases"][2]["review_mask"] = mask
    (tmp_path / "benchmark.json").write_text(json.dumps(manifest), encoding="utf-8")
    control = evaluation.CONTROL
    assert evaluation.row_status(tmp_path, control) == "not evaluated"
    result = evaluation.evaluate(tmp_path, control)
    assert result["comparison"] is None
    assert result["rows"][control]["timing"]["scope"] == "partial"
    assert "blind" not in result["rows"][control]["accuracy"]
    clean = result["rows"][control]["accuracy"]["dev"]["clean"]
    assert (clean["boards"], clean["cases"], clean["squares"]) == (0, 1, 62)
    assert (clean["false_empty"], clean["false_occupied"], clean["uncertain"]) == (1, 0, 0)
    assert clean["colour_scored"] == 1

    manifest["cases"][1]["session"] = "a"
    (tmp_path / "benchmark.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert evaluation.row_status(tmp_path, control) == "stale"
    with pytest.raises(ValueError, match="crosses development"):
        evaluation.evaluate(tmp_path, control)


def test_repeat_workspace_preserves_seed_and_rejects_pilot_blind_leakage(tmp_path, benchmark_model):
    manifest = _workspace(tmp_path)
    repeat = tmp_path / "repeat"
    repeat.mkdir()
    _workspace(repeat)
    for metadata in (repeat / "artifacts").glob("*.json"):
        metadata.write_text('{"seed": 18, "epochs": 22}', encoding="utf-8")
    manifest.update(repeat_workspace="repeat", repeat_seed=18)
    (tmp_path / "benchmark.json").write_text(json.dumps(manifest), encoding="utf-8")
    control = evaluation.CONTROL
    result = evaluation.evaluate(tmp_path)
    repeated = result["repeat_rows"][control]
    assert (repeated["seed"], repeated["selected_epoch"]) == (18, 22)
    assert repeated["comparison_id"] == result["rows"][control]["comparison_id"]
    assert repeated["accuracy"]["blind"]["clean"]["boards"] == 1
    pilot = {"manifest": {"training": {"by_session": {"b": 1}}}}
    (tmp_path / "pilot-report.json").write_text(json.dumps(pilot), encoding="utf-8")
    with pytest.raises(ValueError, match="overlap the original pilot split"):
        evaluation.evaluate(tmp_path)
    assert evaluation.load_results(tmp_path) == result


def test_recommendation_requires_blind_safety_and_repeatable_second_seed():
    def row(latency, *, clean_bad=0, inexact=0, stress_bad=1):
        clean = {
            "boards": 4, "squares": 256, "exact_boards": 4 - inexact, "false_empty": 0,
            "false_occupied": 0, "uncertain": clean_bad, "colour_scored": 8,
            "colour_correct": 8, "colour_mistakes": 0,
        }
        stress = dict(clean, exact_boards=4 - stress_bad, uncertain=stress_bad)
        return {
            "accuracy": {
                "dev": {"clean": dict(clean, exact_boards=4, uncertain=0), "stress": stress},
                "blind": {"clean": clean, "stress": stress},
            },
            "timing": {
                "p95_ms": latency, "scope": "complete",
                "rounds": [{"p95_ms": latency + delta} for delta in (-0.1, 0, 0.1)],
            },
        }

    control, control_mild, residual, residual_mild = evaluation.CANDIDATES[:4]
    rows = {
        control: row(10, clean_bad=2, inexact=1), control_mild: row(10.3, clean_bad=2, inexact=1),
        residual: row(6, clean_bad=2, inexact=2), residual_mild: row(4, clean_bad=3, inexact=2),
    }
    pending = evaluation._compare(rows, {}, cohort_current=True)
    assert pending["candidate"] == control and pending["status"] == "pending"
    assert pending["tradeoffs"][residual_mild]["blind_error_deltas"] == [100 / 256, 0]
    repeated = dict(rows, **{residual: row(5)})
    assert evaluation._compare(rows, repeated, cohort_current=True)["candidate"] == residual
    repeated[residual] = row(9.98)
    assert evaluation._compare(rows, repeated, cohort_current=True)["candidate"] == control
